"""Tests for `pymcap-cli bridge proxy` low-latency routing helpers."""

from __future__ import annotations

import asyncio
import io
import socket
import threading
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock

import numpy as np
import pymcap_cli.cmd.bridge._proxy_runtime as runtime
import pymcap_cli.cmd.bridge.proxy as proxy_module
import pymcap_cli.core.processors.video_compress as video_compress
import pytest
from mcap_codec_support.pointcloud.schemas import POINTCLOUD2
from mcap_codec_support.video import IMAGE
from mcap_codec_support.video.common import EncoderConfig
from pymcap_cli.cmd._roscompress import RoscompressConfig
from pymcap_cli.cmd.bridge._adaptive import (
    AdaptiveVideoRung,
    RungTransition,
    adaptive_video_rungs,
)
from pymcap_cli.cmd.bridge._proxy_dashboard import ProxyDashboard
from pymcap_cli.cmd.bridge._proxy_runtime import (
    IncomingMessage,
    OutboundMessage,
    ProxyMetrics,
    TransformResult,
    TransformWorker,
)
from pymcap_cli.cmd.bridge._proxy_transforms import (
    COMPRESSED_VIDEO_SCHEMA,
    ProxyConfig,
    VideoTransformer,
    create_transformer,
    is_video_keyframe,
)
from pymcap_cli.cmd.bridge.proxy import BridgeProxy, _ChannelState
from pymcap_cli.core.processors.video_compress import ResolvedVideoCompressionBackend
from rich.console import Console
from robo_ws_bridge import WebSocketBridgeClient, WebSocketBridgeServer
from robo_ws_bridge.server import Channel as BridgeChannel
from robo_ws_bridge.server import ConnectionState

if TYPE_CHECKING:
    from collections.abc import Callable

    from mcap_codec_support.video import EncoderMode
    from robo_ws_bridge.server import Channel as ServerChannel
    from robo_ws_bridge.ws_types import ChannelInfo


async def _wait_for(predicate: Callable[[], bool]) -> None:
    for _ in range(50):
        if predicate():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("condition was not reached")


def _proxy_config() -> ProxyConfig:
    return ProxyConfig(
        transform=RoscompressConfig(
            image_format="none",
            pointcloud=False,
        ),
        transform_queue_size=1,
        throttle_hz=0,
        max_message_size=None,
    )


def test_h264_keyframe_detection() -> None:
    assert is_video_keyframe(b"\x00\x00\x00\x01\x65\x88", "h264")
    assert not is_video_keyframe(b"\x00\x00\x01\x41\x9a", "h264")


def test_h265_keyframe_detection() -> None:
    assert is_video_keyframe(b"\x00\x00\x01\x26\x01", "h265")
    assert not is_video_keyframe(b"\x00\x00\x01\x02\x01", "h265")


def test_vp9_keyframe_detection() -> None:
    # VP9 uncompressed header, MSB-first: frame_marker=0b10, profile 0,
    # show_existing_frame=0, then frame_type (0=key). 0x80 = key, 0x84 = inter.
    assert is_video_keyframe(b"\x80", "vp9")
    assert not is_video_keyframe(b"\x84", "vp9")


def test_av1_keyframe_detection() -> None:
    # A sequence-header OBU (type 1) precedes every AV1 key frame; a lone
    # frame OBU (type 6) marks an inter frame. Header byte layout:
    # forbidden(1) type(4) extension(1) has_size(1) reserved(1).
    seq_header_obu = b"\x0a\x01\x00"  # type=1, has_size=1, size=1
    frame_obu = b"\x32\x01\x00"  # type=6, has_size=1, size=1
    assert is_video_keyframe(seq_header_obu, "av1")
    assert not is_video_keyframe(frame_obu, "av1")


def test_bridge_proxy_advertises_transformed_channel(monkeypatch) -> None:
    class DummyTransformer:
        output_schema_name = "std_msgs/msg/String"
        output_schema_text = "string data"
        output_schema_encoding = "ros2msg"
        output_message_encoding = "cdr"
        worker_count = 1

        def transform(self, decoded: object, timestamp_ns: int) -> TransformResult:
            del decoded, timestamp_ns
            return TransformResult({"data": "ok"})

        def close(self) -> None:
            return

    async def run() -> None:
        bridge = BridgeProxy(
            upstream_url="ws://upstream:8765",
            listen_host="127.0.0.1",
            listen_port=8766,
            config=_proxy_config(),
        )
        advertised: list[ServerChannel] = []

        async def fake_advertise(channel: ServerChannel, *, update_registry: bool = True) -> None:
            del update_registry
            advertised.append(channel)

        monkeypatch.setattr(bridge.downstream_server, "advertise_channel", fake_advertise)
        monkeypatch.setattr(bridge, "_create_transformer", lambda _channel: DummyTransformer())

        channel: ChannelInfo = {
            "id": 7,
            "topic": "/chatter",
            "encoding": "cdr",
            "schemaName": "std_msgs/msg/String",
            "schema": "string data",
            "schemaEncoding": "ros2msg",
        }
        await bridge.handle_upstream_advertise(channel)
        try:
            assert len(advertised) == 1
            assert advertised[0].id == 10000
            assert advertised[0].topic == "/chatter"
            assert advertised[0].schema_name == "std_msgs/msg/String"
            assert bridge.metrics.transformed_channel_count == 1
        finally:
            await bridge.stop()

    asyncio.run(run())


class _FakeUpstreamClient:
    def __init__(self) -> None:
        self.is_connected = False
        self.subscribed: list[tuple[int, int]] = []
        self.unsubscribed: list[int] = []

    async def subscribe_to_channel(self, subscription_id: int, channel_id: int) -> None:
        self.subscribed.append((subscription_id, channel_id))

    async def unsubscribe_from_channel(self, subscription_id: int) -> None:
        self.unsubscribed.append(subscription_id)


def test_bridge_proxy_snapshot_reports_state() -> None:
    async def run() -> None:
        bridge = BridgeProxy(
            upstream_url="ws://upstream:8765",
            listen_host="127.0.0.1",
            listen_port=8766,
            config=_proxy_config(),
        )
        try:
            snap = bridge.snapshot()
            assert snap.upstream_channels == 0
            assert snap.transformed_channels == 0
            assert snap.client_count == 0
            assert snap.upstream_connected is False
        finally:
            await bridge.stop()

    asyncio.run(run())


def test_proxy_dashboard_renders_without_error() -> None:
    async def run() -> None:
        bridge = BridgeProxy(
            upstream_url="ws://upstream:8765",
            listen_host="127.0.0.1",
            listen_port=8766,
            config=_proxy_config(),
        )
        try:
            bridge.metrics.upstream_messages_received = 5
            console = Console()
            panel = ProxyDashboard(bridge, console)._render()
            with console.capture() as capture:
                console.print(panel)
            assert "bridge proxy" in capture.get()
            assert "disconnected" in capture.get()
            # The box must not fill a wide terminal: it is redrawn over slow connections.
            wide = Console(width=200)
            with wide.capture() as capture:
                wide.print(panel)
            assert max(map(len, capture.get().splitlines())) < 80
        finally:
            await bridge.stop()

    asyncio.run(run())


def test_proxy_dashboard_run_clears_itself_when_cancelled() -> None:
    async def run() -> None:
        bridge = BridgeProxy(
            upstream_url="ws://upstream:8765",
            listen_host="127.0.0.1",
            listen_port=8766,
            config=_proxy_config(),
        )
        output = io.StringIO()
        console = Console(file=output, force_terminal=True, width=80, height=20, _environ={})
        task = asyncio.create_task(ProxyDashboard(bridge, console).run())
        try:
            await _wait_for(lambda: "Adaptive downgraded" in output.getvalue())
        finally:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            await bridge.stop()
        # Rich ends a transient display by erasing it line by line.
        assert output.getvalue().endswith("\x1b[1A\x1b[2K" * 11)

    asyncio.run(run())


def test_bridge_proxy_defers_upstream_subscribe_until_connected() -> None:
    async def run() -> None:
        bridge = BridgeProxy(
            upstream_url="ws://upstream:8765",
            listen_host="127.0.0.1",
            listen_port=8766,
            config=_proxy_config(),
        )
        fake_upstream = _FakeUpstreamClient()
        bridge.upstream_client = fake_upstream
        websocket = object()

        await bridge.handle_client_subscribe(websocket, 11, 7)

        assert fake_upstream.subscribed == []
        assert bridge._upstream_subscriptions == {7: (1, 1)}

        fake_upstream.is_connected = True
        await bridge.handle_upstream_reconnected()
        await bridge.handle_client_unsubscribe(websocket, 11)

        assert fake_upstream.subscribed == [(1, 7)]
        assert fake_upstream.unsubscribed == [1]

    asyncio.run(run())


def test_create_transformer_builds_image_processor() -> None:
    config = replace(_proxy_config().transform, image_format="jpeg")
    transformer = create_transformer(
        config,
        {
            "id": 3,
            "topic": "/camera/image",
            "encoding": "cdr",
            "schemaName": "sensor_msgs/msg/Image",
            "schema": IMAGE,
            "schemaEncoding": "ros2msg",
        },
    )

    assert transformer is not None
    assert transformer.output_schema_name == "sensor_msgs/msg/CompressedImage"


def test_pointcloud_rule_drops_invalid_points_before_compression(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "pymcap_cli.cmd._pointcloud_cleanup.os.cpu_count",
        lambda: 14,
    )
    config = replace(
        _proxy_config(),
        transform=replace(_proxy_config().transform, pointcloud=True, cloudini_version=6),
    )
    transformer = create_transformer(
        config.transform,
        {
            "id": 9,
            "topic": "/lidar/points",
            "encoding": "cdr",
            "schemaName": "sensor_msgs/msg/PointCloud2",
            "schema": POINTCLOUD2,
            "schemaEncoding": "ros2msg",
        },
    )
    assert transformer is not None
    assert transformer.worker_count == 8

    dtype = np.dtype(
        {
            "names": ["x", "y", "z", "line"],
            "formats": ["<f4", "<f4", "<f4", "u1"],
            "itemsize": 16,
        }
    )
    points = np.zeros(4, dtype=dtype)
    points["x"][:2] = [1.0, 2.0]
    points["y"][:2] = [1.0, 2.0]
    points["z"][:2] = [1.0, 2.0]
    cloud = SimpleNamespace(
        header=SimpleNamespace(
            stamp=SimpleNamespace(sec=1, nanosec=0),
            frame_id="lidar",
        ),
        height=1,
        width=4,
        fields=[
            SimpleNamespace(name="x", offset=0, datatype=7, count=1),
            SimpleNamespace(name="y", offset=4, datatype=7, count=1),
            SimpleNamespace(name="z", offset=8, datatype=7, count=1),
            SimpleNamespace(name="line", offset=12, datatype=2, count=1),
        ],
        is_bigendian=False,
        point_step=16,
        row_step=64,
        data=points.tobytes(),
        is_dense=True,
    )

    result = transformer.transform(cloud, 0)
    transformer.close()

    assert result is not None
    assert result.payload["width"] == 2
    assert bytes(result.payload["compressed_data"]).startswith(b"CLOUDINI_V06")


def test_transform_worker_uses_transformer_worker_count(monkeypatch: pytest.MonkeyPatch) -> None:
    class ConcurrentTransformer:
        output_schema_name = "std_msgs/msg/String"
        output_schema_text = "string data"
        output_schema_encoding = "ros2msg"
        output_message_encoding = "cdr"
        worker_count = 2

        def __init__(self) -> None:
            self.release = threading.Event()
            self.lock = threading.Lock()
            self.active = 0
            self.max_active = 0

        def transform(self, decoded: object, timestamp_ns: int) -> TransformResult:
            del timestamp_ns
            with self.lock:
                self.active += 1
                self.max_active = max(self.max_active, self.active)
            self.release.wait(timeout=2)
            with self.lock:
                self.active -= 1
            return TransformResult({"data": decoded})

        def close(self) -> None:
            return

    async def run() -> None:
        monkeypatch.setattr(
            TransformWorker,
            "_decoder_for",
            lambda _self, _channel: lambda payload: payload,
        )
        monkeypatch.setattr(
            TransformWorker,
            "_encoder_for",
            lambda _self, _transformer: lambda payload: payload["data"],
        )
        transformer = ConcurrentTransformer()
        emitted: list[OutboundMessage] = []

        async def emit(message: OutboundMessage) -> None:
            emitted.append(message)

        worker = TransformWorker(
            channel={
                "id": 3,
                "topic": "/points",
                "encoding": "cdr",
                "schemaName": "std_msgs/msg/String",
                "schema": "string data",
                "schemaEncoding": "ros2msg",
            },
            downstream_id=10,
            transformer=transformer,
            queue_size=1,
            emit=emit,
            metrics=ProxyMetrics(),
        )
        try:
            worker.enqueue(IncomingMessage(1, b"first"))
            await _wait_for(lambda: transformer.active == 1)
            worker.enqueue(IncomingMessage(2, b"second"))
            await _wait_for(lambda: transformer.max_active == 2)
        finally:
            transformer.release.set()
            await worker.close()

    asyncio.run(run())


def test_transform_worker_drops_stale_parallel_completion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class OutOfOrderTransformer:
        output_schema_name = "std_msgs/msg/String"
        output_schema_text = "string data"
        output_schema_encoding = "ros2msg"
        output_message_encoding = "cdr"
        worker_count = 2

        def __init__(self) -> None:
            self.first_started = threading.Event()
            self.release_first = threading.Event()

        def transform(self, decoded: object, timestamp_ns: int) -> TransformResult:
            if timestamp_ns == 1:
                self.first_started.set()
                self.release_first.wait(timeout=2)
            return TransformResult({"data": decoded})

        def close(self) -> None:
            return

    async def run() -> None:
        monkeypatch.setattr(
            TransformWorker,
            "_decoder_for",
            lambda _self, _channel: lambda payload: payload,
        )
        monkeypatch.setattr(
            TransformWorker,
            "_encoder_for",
            lambda _self, _transformer: lambda payload: payload["data"],
        )
        transformer = OutOfOrderTransformer()
        metrics = ProxyMetrics()
        emitted: list[OutboundMessage] = []

        async def emit(message: OutboundMessage) -> None:
            emitted.append(message)

        worker = TransformWorker(
            channel={
                "id": 3,
                "topic": "/points",
                "encoding": "cdr",
                "schemaName": "std_msgs/msg/String",
                "schema": "string data",
                "schemaEncoding": "ros2msg",
            },
            downstream_id=10,
            transformer=transformer,
            queue_size=1,
            emit=emit,
            metrics=metrics,
        )
        try:
            worker.enqueue(IncomingMessage(1, b"first"))
            await _wait_for(transformer.first_started.is_set)
            worker.enqueue(IncomingMessage(2, b"second"))
            await _wait_for(lambda: [message.timestamp_ns for message in emitted] == [2])
            transformer.release_first.set()
            await _wait_for(lambda: metrics.transform_stale_drops == 1)
        finally:
            transformer.release_first.set()
            await worker.close()

        assert [message.timestamp_ns for message in emitted] == [2]

    asyncio.run(run())


class _FakeVideoEncoder:
    def __init__(self, codec_name: str) -> None:
        self.config = EncoderConfig(width=4, height=4, codec_name=codec_name)

    def encode(self, _frame: object) -> bytes:
        return b"\x00\x00\x00\x01\x65"

    def close(self) -> None:
        pass


class _FakeVideoBackend:
    def test_encoder(self, encoder_name: str) -> bool:
        return encoder_name != "missing"

    def resolve_encoder(self, codec: str) -> str:
        return f"{codec}_resolved"

    def decode_image(self, _msg: object, _schema_name: str) -> tuple[bytes, int, int]:
        return b"frame", 4, 4

    def create_encoder(
        self,
        _width: int,
        _height: int,
        codec_name: str,
        _quality: int,
        *,
        input_pix_fmt: str | None = None,
        scale: tuple[int, int] | None = None,
        is_low_latency: bool = False,
    ) -> _FakeVideoEncoder:
        del input_pix_fmt, scale
        assert is_low_latency
        return _FakeVideoEncoder(codec_name)

    def get_pix_fmt(self, _topic: str) -> str | None:
        return None


@pytest.mark.parametrize("backend", ["auto", "ffmpeg-cli", "gstreamer"])
def test_video_transformer_uses_roscompress_backend_resolver(
    monkeypatch: pytest.MonkeyPatch, backend: str
) -> None:
    calls: list[tuple[str, str | None, str]] = []

    def fake_resolve_video_compression_backend(
        *,
        codec: str,
        encoder: str | None,
        backend: EncoderMode,
    ) -> ResolvedVideoCompressionBackend:
        calls.append((codec, encoder, backend.value))
        return ResolvedVideoCompressionBackend(_FakeVideoBackend(), "selected_encoder")

    monkeypatch.setattr(
        video_compress,
        "resolve_video_compression_backend",
        fake_resolve_video_compression_backend,
    )

    transformer = VideoTransformer(
        RoscompressConfig(
            image_format="video",
            codec="h264",
            quality=28,
            encoder=None,
            backend=backend,
            scale=None,
            jpeg_quality=90,
        ),
        "/cam",
    )

    assert calls == [("h264", None, backend)]
    assert transformer._session._encoder_name == "selected_encoder"


def test_bridge_proxy_send_outbound_publishes_via_outbox(monkeypatch: pytest.MonkeyPatch) -> None:
    async def run() -> None:
        bridge = BridgeProxy(
            upstream_url="ws://upstream:8765",
            listen_host="127.0.0.1",
            listen_port=8766,
            config=_proxy_config(),
        )
        published: list[tuple[int, bytes, int | None]] = []

        async def fake_publish(
            channel_id: int, payload: bytes, *, timestamp_ns: int | None = None
        ) -> None:
            published.append((channel_id, payload, timestamp_ns))

        monkeypatch.setattr(bridge.downstream_server, "publish_message", fake_publish)
        try:
            await bridge._send_outbound(OutboundMessage(42, 7, b"data"))
            assert published == [(42, b"data", 7)]
        finally:
            await bridge.stop()

    asyncio.run(run())


def test_bridge_proxy_delivery_policy_follows_schema(monkeypatch: pytest.MonkeyPatch) -> None:
    async def run() -> None:
        bridge = BridgeProxy(
            upstream_url="ws://upstream:8765",
            listen_host="127.0.0.1",
            listen_port=8766,
            config=_proxy_config(),
        )
        captured: dict[str, str] = {}

        async def fake_advertise(channel: ServerChannel, *, update_registry: bool = True) -> None:
            del update_registry
            captured[channel.schema_name] = channel.delivery

        monkeypatch.setattr(bridge.downstream_server, "advertise_channel", fake_advertise)
        try:
            # Standalone frames may be dropped for a slow client (latest-wins).
            await bridge.handle_upstream_advertise(
                {
                    "id": 1,
                    "topic": "/cam",
                    "encoding": "cdr",
                    "schemaName": "sensor_msgs/msg/Image",
                    "schema": "image",
                    "schemaEncoding": "ros2msg",
                }
            )
            # Encoded video must never be dropped mid-GOP (reliable).
            await bridge.handle_upstream_advertise(
                {
                    "id": 2,
                    "topic": "/cam/video",
                    "encoding": "cdr",
                    "schemaName": COMPRESSED_VIDEO_SCHEMA,
                    "schema": "video",
                    "schemaEncoding": "ros2msg",
                }
            )
            # Non-frame data is reliable by default.
            await bridge.handle_upstream_advertise(
                {
                    "id": 3,
                    "topic": "/chatter",
                    "encoding": "cdr",
                    "schemaName": "std_msgs/msg/String",
                    "schema": "string data",
                    "schemaEncoding": "ros2msg",
                }
            )
            assert captured["sensor_msgs/msg/Image"] == "latest"
            assert captured[COMPRESSED_VIDEO_SCHEMA] == "reliable"
            assert captured["std_msgs/msg/String"] == "reliable"
        finally:
            await bridge.stop()

    asyncio.run(run())


class _FakeVideoTransformer(VideoTransformer):
    """A VideoTransformer that records reconfigure requests without a real encoder."""

    output_schema_name = COMPRESSED_VIDEO_SCHEMA
    output_schema_text = "video"
    output_schema_encoding = "ros2msg"
    output_message_encoding = "cdr"
    worker_count = 1

    def __init__(self) -> None:
        self.scale_requests: list[float] = []

    def request_scale_factor(self, scale_factor: float) -> None:
        self.scale_requests.append(scale_factor)


def _adaptive_state(downstream_id: int, transformer: VideoTransformer | None) -> _ChannelState:
    info: ChannelInfo = {
        "id": downstream_id,
        "topic": "/cam/video",
        "encoding": "cdr",
        "schemaName": COMPRESSED_VIDEO_SCHEMA,
        "schema": "video",
        "schemaEncoding": "ros2msg",
    }
    return _ChannelState(
        upstream_info=info,
        downstream_info=info,
        downstream_id=downstream_id,
        worker=None,
        throttle_hz=0.0,
        transformer=transformer,
        is_adaptive_video=True,
    )


def test_bridge_proxy_apply_rung_reconfigures_only_on_scale_change() -> None:
    async def run() -> None:
        bridge = BridgeProxy(
            upstream_url="ws://upstream:8765",
            listen_host="127.0.0.1",
            listen_port=8766,
            config=_proxy_config(),
        )
        transformer = _FakeVideoTransformer()
        state = _adaptive_state(500, transformer)
        try:
            # A frame-rate-only step keeps the encoder (no resolution change).
            bridge._apply_rung(
                state,
                RungTransition(AdaptiveVideoRung(28, 1.0, 30.0), AdaptiveVideoRung(28, 1.0, 20.0)),
            )
            assert transformer.scale_requests == []
            # A resolution step reconfigures the encoder.
            bridge._apply_rung(
                state,
                RungTransition(AdaptiveVideoRung(28, 1.0, 2.0), AdaptiveVideoRung(28, 0.5, 2.0)),
            )
            assert transformer.scale_requests == [0.5]
        finally:
            await bridge.stop()

    asyncio.run(run())


def test_bridge_proxy_adaptive_enforces_frame_rate_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    async def run() -> None:
        bridge = BridgeProxy(
            upstream_url="ws://upstream:8765",
            listen_host="127.0.0.1",
            listen_port=8766,
            config=_proxy_config(),
        )
        state = _adaptive_state(500, None)
        bridge._governor.register(500, adaptive_video_rungs(28))
        monkeypatch.setattr(
            bridge.downstream_server, "are_all_subscribers_busy", lambda _channel_id: False
        )
        try:
            # The top rung still caps at 30 fps, so a rapid second frame is dropped.
            assert not bridge._adaptive_should_drop(state)
            assert bridge._adaptive_should_drop(state)
            assert bridge.metrics.adaptive_frames_dropped == 1
        finally:
            await bridge.stop()

    asyncio.run(run())


def test_video_transformer_rebuilds_session_on_scale_factor_change(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_resolve_video_compression_backend(
        *, codec: str, encoder: str | None, backend: EncoderMode
    ) -> ResolvedVideoCompressionBackend:
        del codec, encoder, backend
        return ResolvedVideoCompressionBackend(_FakeVideoBackend(), "selected_encoder")

    monkeypatch.setattr(
        video_compress,
        "resolve_video_compression_backend",
        fake_resolve_video_compression_backend,
    )

    class _FakeSession:
        encoder = None

        def __init__(self, scale_factor: float) -> None:
            self.scale_factor = scale_factor

        def decode_image(self, _live: object, _schema: str) -> tuple[bytes, int, int]:
            return b"frame", 640, 480

        def encode_with_fallback(self, _frame: bytes, _w: int, _h: int) -> SimpleNamespace:
            return SimpleNamespace(failed=False, data=b"\x00\x00\x00\x01\x65")

        def close(self) -> None:
            return

    class _FakeImage:
        _type = "sensor_msgs/msg/Image"

        def __init__(self) -> None:
            self.header = SimpleNamespace(stamp=SimpleNamespace(sec=1, nanosec=2), frame_id="cam")

    transformer = VideoTransformer(
        RoscompressConfig(
            image_format="video",
            codec="h264",
            quality=28,
            encoder=None,
            backend="auto",
            scale=None,
            jpeg_quality=90,
        ),
        "/cam",
    )
    built: list[tuple[float, int, int]] = []

    def fake_build(*, scale_factor: float, width: int, height: int) -> _FakeSession:
        built.append((scale_factor, width, height))
        return _FakeSession(scale_factor)

    monkeypatch.setattr(transformer, "_session", _FakeSession(1.0))
    monkeypatch.setattr(transformer, "_build_session", fake_build)

    decoded = _FakeImage()
    assert transformer.transform(decoded, 0) is not None
    assert built == []  # no rung change yet

    transformer.request_scale_factor(0.5)
    assert transformer.transform(decoded, 0) is not None
    assert built == [(0.5, 640, 480)]
    assert transformer._applied_scale_factor == 0.5


def test_video_transformer_pairs_delayed_packets_with_their_own_header(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _DelayedSession:
        """Returns each frame's packet one frame later, like an encoder that buffers."""

        def __init__(self) -> None:
            self.encoder: object = object()
            self._previous: bytes | None = None

        def decode_image(self, live: SimpleNamespace, _schema: str) -> tuple[bytes, int, int]:
            return live.decoded_message.data, 4, 4

        def encode_with_fallback(self, frame: bytes, _w: int, _h: int) -> SimpleNamespace:
            if frame == b"restart":
                self.encoder = object()
                self._previous = None
            data, self._previous = self._previous, frame
            return SimpleNamespace(failed=False, data=data)

    class _FakeImage:
        _type = "sensor_msgs/msg/Image"

        def __init__(self, sec: int, data: bytes) -> None:
            self.header = SimpleNamespace(
                stamp=SimpleNamespace(sec=sec, nanosec=0), frame_id="CAM_FRONT"
            )
            self.data = data

    monkeypatch.setattr(
        video_compress,
        "resolve_video_compression_backend",
        lambda **_kwargs: ResolvedVideoCompressionBackend(_FakeVideoBackend(), "encoder"),
    )
    transformer = VideoTransformer(RoscompressConfig(image_format="video"), "/CAM_FRONT/image")
    monkeypatch.setattr(transformer, "_session", _DelayedSession())
    monkeypatch.setattr(
        transformer, "_build_payload", lambda *, stamp_sec, data, **_kwargs: (stamp_sec, data)
    )

    results = [
        transformer.transform(_FakeImage(sec, data), 0)
        for sec, data in enumerate([b"a", b"b", b"restart", b"c", b"d"])
    ]

    assert [result.payload if result else None for result in results] == [
        None,
        (0, b"a"),
        None,
        (2, b"restart"),
        (3, b"c"),
    ]


def test_transform_worker_reports_consecutive_failures_once(monkeypatch):
    errors = []
    monkeypatch.setattr(runtime.logger, "exception", lambda *args: errors.append(args))
    monkeypatch.setattr(TransformWorker, "_decoder_for", lambda *_args: lambda payload: payload)
    monkeypatch.setattr(TransformWorker, "_encoder_for", lambda *_args: lambda _payload: b"ok")

    class Transformer:
        output_schema_name = "std_msgs/msg/String"
        output_schema_text = "string data"
        output_schema_encoding = "ros2msg"
        output_message_encoding = "cdr"
        worker_count = 1

        def transform(self, decoded, _timestamp_ns):
            if decoded == b"fail":
                raise RuntimeError("ffprobe not found")
            return TransformResult({"data": "ok"})

        def close(self):
            pass

    async def run():
        async def emit(_message):
            pass

        metrics = ProxyMetrics()
        worker = TransformWorker(
            channel={"id": 1, "topic": "/camera/image_raw", "encoding": "cdr"},
            downstream_id=2,
            transformer=Transformer(),
            queue_size=1,
            emit=emit,
            metrics=metrics,
        )
        try:
            for payload in (b"fail", b"fail", b"ok", b"fail", b"fail"):
                worker.enqueue(IncomingMessage(1, payload))
                await worker._queue.join()
        finally:
            await worker.close()
        assert metrics.transform_errors == 4
        assert len(errors) == 2

    asyncio.run(run())


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def test_proxy_resumes_delivery_when_upstream_channel_is_advertised_again() -> None:
    async def run() -> list[bytes]:
        upstream_port, proxy_port = _free_port(), _free_port()
        channel = BridgeChannel(1, "/lidar_top", "cdr", "std_msgs/msg/String", "string data")
        upstream = WebSocketBridgeServer(host="127.0.0.1", port=upstream_port)
        await upstream.start()
        await upstream.advertise_channel(channel)
        proxy = BridgeProxy(
            upstream_url=f"ws://127.0.0.1:{upstream_port}",
            listen_host="127.0.0.1",
            listen_port=proxy_port,
            config=_proxy_config(),
        )
        proxy_task = asyncio.create_task(proxy.start())
        await _wait_for(lambda: 1 in proxy._channels)
        client = WebSocketBridgeClient(f"ws://127.0.0.1:{proxy_port}")
        received: list[bytes] = []
        client.on_message(lambda _channel, _ts, data: received.append(data))
        try:
            await client.connect()
            await client.subscribe("/lidar_top")
            await _wait_for(lambda: len(upstream.get_subscriptions_for_channel(1)) == 1)
            await upstream.publish_message(1, b"before", timestamp_ns=1)
            await _wait_for(lambda: received == [b"before"])

            await upstream.unadvertise([1])
            await _wait_for(lambda: 1 not in client.channels)
            await upstream.advertise_channel(channel)
            await _wait_for(lambda: len(upstream.get_subscriptions_for_channel(1)) == 1)
            await upstream.publish_message(1, b"after", timestamp_ns=2)
            await _wait_for(lambda: len(received) > 1)
            return received
        finally:
            await client.disconnect()
            await proxy.stop()
            await proxy_task
            await upstream.stop()

    assert asyncio.run(asyncio.wait_for(run(), 20)) == [b"before", b"after"]


def test_proxy_follows_topic_when_restarted_upstream_reassigns_channel_ids() -> None:
    async def run() -> tuple[list[tuple[str, bytes]], list[str]]:
        upstream_port, proxy_port = _free_port(), _free_port()
        lidar = BridgeChannel(1, "/lidar_top", "cdr", "std_msgs/msg/String", "string data")
        upstream = WebSocketBridgeServer(host="127.0.0.1", port=upstream_port)
        await upstream.start()
        await upstream.advertise_channel(lidar)
        proxy = BridgeProxy(
            upstream_url=f"ws://127.0.0.1:{upstream_port}",
            listen_host="127.0.0.1",
            listen_port=proxy_port,
            config=_proxy_config(),
        )
        proxy.upstream_client._min_retry_delay = 0.05
        proxy_task = asyncio.create_task(proxy.start())
        await _wait_for(lambda: 1 in proxy._channels)
        client = WebSocketBridgeClient(f"ws://127.0.0.1:{proxy_port}")
        late_client = WebSocketBridgeClient(f"ws://127.0.0.1:{proxy_port}")
        received: list[tuple[str, bytes]] = []
        client.on_message(lambda channel, _ts, data: received.append((channel["topic"], data)))
        try:
            await client.connect()
            await client.subscribe("/lidar_top")
            await _wait_for(lambda: len(upstream.get_subscriptions_for_channel(1)) == 1)

            await upstream.stop()
            await _wait_for(lambda: not proxy._channels and not client.channels)
            await late_client.connect()
            await asyncio.sleep(0.05)
            stale_topics = [channel["topic"] for channel in late_client.channels.values()]

            upstream = WebSocketBridgeServer(host="127.0.0.1", port=upstream_port)
            upstream.register_channel(replace(lidar, topic="/cam_front"))
            upstream.register_channel(replace(lidar, id=2))
            await upstream.start()
            for _ in range(10):
                if upstream.get_subscriptions_for_channel(2):
                    break
                await asyncio.sleep(0.3)
            await upstream.publish_message(1, b"camera", timestamp_ns=1)
            await upstream.publish_message(2, b"lidar", timestamp_ns=2)
            await _wait_for(lambda: bool(received))
            return received, stale_topics
        finally:
            await client.disconnect()
            await late_client.disconnect()
            await proxy.stop()
            await proxy_task
            await upstream.stop()

    received, stale_topics = asyncio.run(asyncio.wait_for(run(), 20))
    assert received == [("/lidar_top", b"lidar")]
    assert stale_topics == []


class _SlowClosingWorker:
    def __init__(self) -> None:
        self.release = asyncio.Event()

    async def close(self) -> None:
        await self.release.wait()


def _proxied_channel(
    bridge: BridgeProxy, upstream_id: int, downstream_id: int, topic: str
) -> _ChannelState:
    info: ChannelInfo = {
        "id": upstream_id,
        "topic": topic,
        "encoding": "cdr",
        "schemaName": "std_msgs/msg/String",
        "schema": "string data",
        "schemaEncoding": "ros2msg",
    }
    state = _ChannelState(
        upstream_info=info,
        downstream_info={**info, "id": downstream_id},
        downstream_id=downstream_id,
        worker=None,
        throttle_hz=0,
    )
    bridge._channels[upstream_id] = state
    bridge._downstream_to_upstream[downstream_id] = upstream_id
    return state


def _bridge_with_subscriber(channel_ids: dict[int, int]) -> BridgeProxy:
    """Create a proxy whose one client has subscriptions ``{subscription_id: downstream_id}``."""
    bridge = BridgeProxy(
        upstream_url="ws://upstream:8765",
        listen_host="127.0.0.1",
        listen_port=8766,
        config=_proxy_config(),
    )
    websocket = AsyncMock()
    state = ConnectionState(websocket=websocket)
    state.subscriptions.update(channel_ids)
    bridge.downstream_server._connections[websocket] = state
    return bridge


def test_proxy_unadvertise_keeps_channel_whose_upstream_id_matches_a_downstream_id() -> None:
    async def run() -> dict[int, tuple[int, int]]:
        bridge = _bridge_with_subscriber({1: 10000, 2: 10001})
        withdrawn = _proxied_channel(bridge, 7, 10000, "/cam_front")
        _proxied_channel(bridge, 10000, 10001, "/cam_back")
        websocket = next(iter(bridge.downstream_server._connections))
        await bridge.handle_client_subscribe(websocket, 1, 10000)
        await bridge.handle_client_subscribe(websocket, 2, 10001)
        await bridge.handle_upstream_unadvertise(withdrawn.upstream_info)
        return bridge._upstream_subscriptions

    assert asyncio.run(run()) == {10000: (2, 1)}


def test_proxy_reconnect_waits_for_disconnect_teardown() -> None:
    async def run() -> tuple[bool, dict[int, tuple[int, int]]]:
        bridge = _bridge_with_subscriber({1: 10000, 2: 5})
        worker = _SlowClosingWorker()
        _proxied_channel(bridge, 7, 10000, "/cam_front").worker = worker
        _proxied_channel(bridge, 5, 5, "/tf")
        websocket = next(iter(bridge.downstream_server._connections))
        await bridge.handle_client_subscribe(websocket, 1, 10000)
        await bridge.handle_client_subscribe(websocket, 2, 5)
        teardown = asyncio.create_task(bridge.handle_upstream_disconnected())
        await asyncio.sleep(0)
        restore = asyncio.create_task(bridge.handle_upstream_reconnected())
        await asyncio.sleep(0.01)
        was_restored_early = restore.done()
        worker.release.set()
        await asyncio.gather(teardown, restore)
        return was_restored_early, bridge._upstream_subscriptions

    assert asyncio.run(run()) == (False, {})


def test_bridge_proxy_prints_a_websocket_link_per_address_without_webtransport(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output = io.StringIO()
    monkeypatch.setattr(proxy_module, "console", Console(file=output, width=40))
    monkeypatch.setattr(
        proxy_module, "display_hosts", lambda _host: ["localhost", "100.101.102.103", "192.0.2.10"]
    )
    bridge = BridgeProxy(
        upstream_url="ws://127.0.0.1:1",
        listen_host="0.0.0.0",  # noqa: S104
        listen_port=8766,
        config=ProxyConfig(
            transform=RoscompressConfig(image_format="none", pointcloud=False),
            transform_queue_size=1,
            throttle_hz=0,
            max_message_size=None,
        ),
    )

    bridge._print_links()

    prefix = "https://digitalis.marko.im/?ds=foxglove-websocket&ds.url=ws%3A%2F%2F"
    text = output.getvalue()
    # The robot's own address comes last: the browser is usually elsewhere.
    assert [word for word in text.split() if word.startswith("https://")] == [
        f"{prefix}100.101.102.103%3A8766",
        f"{prefix}192.0.2.10%3A8766",
        f"{prefix}localhost%3A8766",
    ]
    assert "Tailscale: 100.101.102.103" in text
    assert "Browsers may block ws://" in text


def test_bridge_proxy_prints_ipv6_hosts(monkeypatch: pytest.MonkeyPatch) -> None:
    output = io.StringIO()
    monkeypatch.setattr(proxy_module, "console", Console(file=output, width=40))
    bridge = BridgeProxy(
        upstream_url="ws://127.0.0.1:1",
        listen_host="fd00::1",
        listen_port=8766,
        config=ProxyConfig(
            transform=RoscompressConfig(image_format="none", pointcloud=False),
            transform_queue_size=1,
            throttle_hz=0,
            max_message_size=None,
        ),
    )

    bridge._print_links()

    # Rich reads an unescaped [fd00::1] as a markup tag and drops it.
    assert "Network: [fd00::1]\n" in output.getvalue()
    assert "  ws://[fd00::1]:8766\n" in output.getvalue()
