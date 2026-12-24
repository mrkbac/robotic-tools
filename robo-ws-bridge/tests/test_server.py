"""Tests for Foxglove WebSocket server publishing helpers."""

import asyncio
import json
import logging
import socket
import struct
from collections.abc import Callable
from contextlib import suppress
from unittest.mock import AsyncMock

import pytest
from robo_ws_bridge import (
    PlaybackCommand,
    PlaybackControlRequest,
    PlaybackState,
    PlaybackStatus,
    StatusLevel,
    WebSocketBridgeEndpoint,
    WebSocketBridgeServer,
    install_invalid_handshake_log_filter,
)
from robo_ws_bridge.client import WebSocketBridgeClient
from robo_ws_bridge.server import (
    Channel,
    ConnectionOutbox,
    ConnectionState,
    StreamMultiplexedConnection,
)
from robo_ws_bridge.ws_types import (
    BinaryOpCodes,
    RemoveStatusMessage,
    ServerInfoMessage,
    StatusMessage,
)
from websockets.asyncio.client import connect
from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed, InvalidHandshake


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def test_publish_time_broadcasts_time_frame() -> None:
    port = _free_port()

    async def run() -> bytes:
        server = WebSocketBridgeServer(host="127.0.0.1", port=port, capabilities=["time"])
        await server.start()
        try:
            async with connect(
                f"ws://127.0.0.1:{port}", subprotocols=["foxglove.websocket.v1"]
            ) as websocket:
                server_info = json.loads(await websocket.recv())
                assert server_info["capabilities"] == ["time"]
                await server.publish_time(123456789)
                frame = await websocket.recv()
                assert isinstance(frame, bytes)
                return frame
        finally:
            await server.stop()

    frame = asyncio.run(run())
    assert frame == struct.pack("<BQ", int(BinaryOpCodes.TIME), 123456789)


def test_playback_control_round_trips_over_sdk_subprotocol() -> None:
    port = _free_port()
    seen_requests: list[PlaybackControlRequest] = []
    start_time = 12_345_678_901
    end_time = 23_456_789_012

    async def run() -> tuple[ServerInfoMessage, bytes, str | None]:
        server = WebSocketBridgeServer(
            host="127.0.0.1",
            port=port,
            session_id="recording-1",
            playback_time_range=(start_time, end_time),
        )

        async def control(request: PlaybackControlRequest) -> PlaybackState:
            seen_requests.append(request)
            return PlaybackState(
                status=PlaybackStatus.PLAYING,
                current_time=request.seek_time if request.seek_time is not None else start_time,
                playback_speed=request.playback_speed,
                did_seek=request.seek_time is not None,
            )

        server.on_playback_control(control)
        await server.start()
        try:
            async with connect(
                f"ws://127.0.0.1:{port}", subprotocols=["foxglove.sdk.v1"]
            ) as websocket:
                server_info: ServerInfoMessage = json.loads(await websocket.recv())
                request_id = b"request-7"
                request = (
                    struct.pack(
                        "<BBfBQI",
                        int(BinaryOpCodes.PLAYBACK_CONTROL_REQUEST),
                        int(PlaybackCommand.PLAY),
                        1.5,
                        1,
                        17_000_000_000,
                        len(request_id),
                    )
                    + request_id
                )
                await websocket.send(request)
                response = await websocket.recv()
                assert isinstance(response, bytes)
                return server_info, response, websocket.subprotocol
        finally:
            await server.stop()

    server_info, response, subprotocol = asyncio.run(run())

    assert subprotocol == "foxglove.sdk.v1"
    assert server_info["capabilities"] == ["playbackControl"]
    assert server_info["sessionId"] == "recording-1"
    assert server_info["dataStartTime"] == {"sec": 12, "nsec": 345_678_901}
    assert server_info["dataEndTime"] == {"sec": 23, "nsec": 456_789_012}
    assert seen_requests == [
        PlaybackControlRequest(
            playback_command=PlaybackCommand.PLAY,
            playback_speed=1.5,
            seek_time=17_000_000_000,
            request_id="request-7",
        )
    ]
    assert response == (
        struct.pack(
            "<BBQfBI",
            int(BinaryOpCodes.PLAYBACK_STATE),
            int(PlaybackStatus.PLAYING),
            17_000_000_000,
            1.5,
            1,
            len(b"request-7"),
        )
        + b"request-7"
    )


def test_playback_control_state_is_broadcast_to_all_clients() -> None:
    port = _free_port()

    async def run() -> tuple[bytes, bytes]:
        server = WebSocketBridgeServer(
            host="127.0.0.1",
            port=port,
            playback_time_range=(100, 200),
        )
        server.on_playback_control(
            lambda request: PlaybackState(
                status=PlaybackStatus.PAUSED,
                current_time=150,
                playback_speed=request.playback_speed,
                did_seek=False,
            )
        )
        await server.start()
        first = await connect(f"ws://127.0.0.1:{port}", subprotocols=["foxglove.sdk.v1"])
        second = await connect(f"ws://127.0.0.1:{port}", subprotocols=["foxglove.sdk.v1"])
        try:
            await first.recv()
            await second.recv()
            request_id = b"pause"
            await first.send(
                struct.pack(
                    "<BBfBQI",
                    int(BinaryOpCodes.PLAYBACK_CONTROL_REQUEST),
                    int(PlaybackCommand.PAUSE),
                    0.5,
                    0,
                    0,
                    len(request_id),
                )
                + request_id
            )
            first_response, second_response = await asyncio.gather(first.recv(), second.recv())
            assert isinstance(first_response, bytes)
            assert isinstance(second_response, bytes)
            return first_response, second_response
        finally:
            await first.close()
            await second.close()
            await server.stop()

    first_response, second_response = asyncio.run(run())
    assert first_response == second_response
    assert first_response[0] == int(BinaryOpCodes.PLAYBACK_STATE)


def test_playback_state_is_sent_to_clients_connecting_after_broadcast() -> None:
    port = _free_port()
    playback_state = PlaybackState(
        status=PlaybackStatus.PLAYING,
        current_time=125,
        playback_speed=2.0,
        did_seek=False,
        request_id="old-request",
    )

    async def run() -> bytes:
        server = WebSocketBridgeServer(
            host="127.0.0.1",
            port=port,
            playback_time_range=(100, 200),
        )
        server.register_channel(Channel(1, "/data", "raw", "example/Raw", "bytes data"))
        server.broadcast_playback_state(playback_state)
        await server.start()
        try:
            async with connect(
                f"ws://127.0.0.1:{port}", subprotocols=["foxglove.sdk.v1"]
            ) as websocket:
                await websocket.recv()
                advertisement = json.loads(await websocket.recv())
                assert advertisement["op"] == "advertise"
                response = await asyncio.wait_for(websocket.recv(), timeout=0.1)
                assert isinstance(response, bytes)
                return response
        finally:
            await server.stop()

    assert asyncio.run(run()) == struct.pack(
        "<BBQfBI",
        int(BinaryOpCodes.PLAYBACK_STATE),
        int(PlaybackStatus.PLAYING),
        125,
        2.0,
        0,
        0,
    )


def test_playback_control_handler_rejection_keeps_connection_open() -> None:
    port = _free_port()

    async def run() -> dict[str, str | int]:
        server = WebSocketBridgeServer(
            host="127.0.0.1",
            port=port,
            playback_time_range=(100, 200),
        )

        def reject(_request: PlaybackControlRequest) -> PlaybackState:
            raise ValueError("unsupported playback speed")

        server.on_playback_control(reject)
        await server.start()
        try:
            async with connect(
                f"ws://127.0.0.1:{port}", subprotocols=["foxglove.sdk.v1"]
            ) as websocket:
                await websocket.recv()
                request_id = b"invalid"
                await websocket.send(
                    struct.pack(
                        "<BBfBQI",
                        int(BinaryOpCodes.PLAYBACK_CONTROL_REQUEST),
                        int(PlaybackCommand.PLAY),
                        0,
                        0,
                        0,
                        len(request_id),
                    )
                    + request_id
                )
                response: dict[str, str | int] = json.loads(await websocket.recv())
                await websocket.ping()
                return response
        finally:
            await server.stop()

    assert asyncio.run(run()) == {
        "op": "status",
        "level": 2,
        "message": "unsupported playback speed",
    }


@pytest.mark.parametrize("time_range", [(-1, 10), (11, 10)])
def test_playback_control_rejects_invalid_time_range(time_range: tuple[int, int]) -> None:
    with pytest.raises(ValueError, match="playback_time_range"):
        WebSocketBridgeEndpoint(playback_time_range=time_range)


def test_playback_control_capability_requires_time_range() -> None:
    with pytest.raises(ValueError, match="playbackControl requires playback_time_range"):
        WebSocketBridgeEndpoint(capabilities=["playbackControl"])


def test_session_id_rotates_and_notifies_connected_clients() -> None:
    port = _free_port()

    async def run() -> tuple[ServerInfoMessage, ServerInfoMessage, ServerInfoMessage, str]:
        server = WebSocketBridgeServer(host="127.0.0.1", port=port)
        await server.start()
        try:
            async with connect(
                f"ws://127.0.0.1:{port}", subprotocols=["foxglove.sdk.v1"]
            ) as websocket:
                initial: ServerInfoMessage = json.loads(await websocket.recv())
                generated_session_id = await server.clear_session()
                generated: ServerInfoMessage = json.loads(await websocket.recv())
                await server.clear_session("recording-2")
                explicit: ServerInfoMessage = json.loads(await websocket.recv())
                return initial, generated, explicit, generated_session_id
        finally:
            await server.stop()

    initial, generated, explicit, generated_session_id = asyncio.run(run())
    assert initial["sessionId"]
    assert generated_session_id != initial["sessionId"]
    assert generated["sessionId"] == generated_session_id
    assert explicit["sessionId"] == "recording-2"


def test_status_message_can_be_removed_by_stable_id() -> None:
    port = _free_port()

    async def run() -> tuple[StatusMessage, RemoveStatusMessage]:
        server = WebSocketBridgeServer(host="127.0.0.1", port=port)
        await server.start()
        try:
            async with connect(
                f"ws://127.0.0.1:{port}", subprotocols=["foxglove.websocket.v1"]
            ) as websocket:
                await websocket.recv()
                await server.send_status(
                    StatusLevel.ERROR,
                    "Playback failed",
                    status_id="playback",
                )
                status: StatusMessage = json.loads(await websocket.recv())
                await server.remove_status(["playback"])
                removed: RemoveStatusMessage = json.loads(await websocket.recv())
                return status, removed
        finally:
            await server.stop()

    status, removed = asyncio.run(run())
    assert status == {
        "op": "status",
        "level": int(StatusLevel.ERROR),
        "message": "Playback failed",
        "id": "playback",
    }
    assert removed == {"op": "removeStatus", "statusIds": ["playback"]}


def test_outbox_clear_data_preserves_reliable_control_frames() -> None:
    async def run() -> bytes:
        outbox = ConnectionOutbox()
        outbox.offer(1, b"message", delivery="reliable")
        outbox.offer(-1, b"time", delivery="latest")
        outbox.offer(-2, b"control", delivery="reliable")

        outbox.clear_data()
        frame = await outbox.next_frame()
        assert isinstance(frame.payload, bytes)
        return frame.payload

    assert asyncio.run(run()) == b"control"


def test_endpoint_can_share_listener_and_isolates_channels_by_path() -> None:
    port = _free_port()

    async def run() -> tuple[str, str]:
        first = WebSocketBridgeEndpoint(name="first")
        first.register_channel(Channel(1, "/first", "raw", "bytes", ""))
        second = WebSocketBridgeEndpoint(name="second")
        second.register_channel(Channel(1, "/second", "raw", "bytes", ""))

        async def route(websocket) -> None:
            assert websocket.request is not None
            endpoint = first if websocket.request.path == "/first" else second
            await endpoint.handle_connection(websocket)

        server = await serve(
            route,
            "127.0.0.1",
            port,
            subprotocols=["foxglove.websocket.v1"],
        )
        try:
            async with connect(
                f"ws://127.0.0.1:{port}/first",
                subprotocols=["foxglove.websocket.v1"],
            ) as websocket:
                await websocket.recv()
                advertised = json.loads(await websocket.recv())
                first_topic = advertised["channels"][0]["topic"]
            async with connect(
                f"ws://127.0.0.1:{port}/second",
                subprotocols=["foxglove.websocket.v1"],
            ) as websocket:
                await websocket.recv()
                advertised = json.loads(await websocket.recv())
                second_topic = advertised["channels"][0]["topic"]
            return first_topic, second_topic
        finally:
            server.close()
            await server.wait_closed()

    assert asyncio.run(run()) == ("/first", "/second")


def test_bridge_server_handles_non_websocket_clients_without_traceback(caplog) -> None:
    port = _free_port()
    response = b""

    async def run() -> None:
        nonlocal response
        server = WebSocketBridgeServer(host="127.0.0.1", port=port)
        await server.start()
        try:
            reader, writer = await asyncio.open_connection("127.0.0.1", port)
            writer.write(b"GET / HTTP/1.0\r\nHost: example\r\n\r\n")
            await writer.drain()
            with suppress(ConnectionError):
                response = await reader.read()
            writer.close()
            with suppress(ConnectionError):
                await writer.wait_closed()
        finally:
            await server.stop()

    with caplog.at_level(logging.WARNING, logger="websockets.server"):
        asyncio.run(run())

    records = [record for record in caplog.records if record.name == "websockets.server"]
    assert not response or response.startswith(b"HTTP/1.1 ")
    assert all(record.levelno < logging.ERROR for record in records)
    assert all(record.exc_info is None for record in records)
    if records:
        assert any("HTTP/1.0" in record.getMessage() for record in records)


def test_invalid_handshake_log_filter_removes_traceback(caplog) -> None:
    install_invalid_handshake_log_filter()
    logger = logging.getLogger("websockets.server")

    with caplog.at_level(logging.WARNING, logger=logger.name):
        exception = InvalidHandshake("invalid upgrade")
        exception.__cause__ = ValueError("HTTP/1.0")
        logger.error(
            "opening handshake failed",
            exc_info=(InvalidHandshake, exception, None),
        )

    record = caplog.records[-1]
    assert record.levelno == logging.WARNING
    assert record.exc_info is None
    assert record.getMessage() == (
        "rejected invalid WebSocket handshake: invalid upgrade (HTTP/1.0)"
    )


def test_invalid_handshake_log_filter_preserves_unrelated_records(caplog) -> None:
    install_invalid_handshake_log_filter()
    logger = logging.getLogger("websockets.server")
    exception = ValueError("unrelated")

    with caplog.at_level(logging.WARNING, logger=logger.name):
        logger.warning("ordinary warning", exc_info=False)
        logger.error(
            "unrelated failure",
            exc_info=(ValueError, exception, None),
        )

    warning, error = caplog.records
    assert warning.getMessage() == "ordinary warning"
    assert warning.exc_info is False
    assert error.levelno == logging.ERROR
    assert error.exc_info == (ValueError, exception, None)


def test_outbox_latest_channel_keeps_only_newest_frame() -> None:
    outbox = ConnectionOutbox()
    outbox.offer(7, b"a" * 100, delivery="latest")
    outbox.offer(7, b"b" * 100, delivery="latest")
    outbox.offer(8, b"c" * 100, delivery="latest")

    assert outbox.pending_bytes == 200
    assert outbox.dropped_frames == 1

    async def drain(count: int) -> list[bytes]:
        return [(await outbox.next_frame()).payload for _ in range(count)]

    frames = asyncio.run(drain(2))
    assert set(frames) == {b"b" * 100, b"c" * 100}
    assert outbox.pending_bytes == 0


def test_sender_stops_cleanly_when_client_disconnects() -> None:
    endpoint = WebSocketBridgeEndpoint()
    websocket = AsyncMock()
    websocket.send.side_effect = ConnectionClosed(None, None)
    state = ConnectionState(websocket=websocket)
    state.outbox.offer(7, b"frame", delivery="reliable")

    asyncio.run(endpoint._run_sender(state))

    websocket.send.assert_awaited_once_with(b"frame")
    assert not state.outbox.is_key_busy(7)


def test_outbox_reliable_frames_keep_order_and_hard_cap_drops() -> None:
    outbox = ConnectionOutbox(hard_limit_bytes=250)
    outbox.offer(1, b"first", delivery="reliable")
    outbox.offer(1, b"second", delivery="reliable")
    outbox.offer(1, b"x" * 300, delivery="reliable")
    assert outbox.dropped_frames == 1

    async def drain(count: int) -> list[bytes]:
        return [(await outbox.next_frame()).payload for _ in range(count)]

    assert asyncio.run(drain(2)) == [b"first", b"second"]


def test_outbox_time_frame_does_not_starve_reliable_control() -> None:
    outbox = ConnectionOutbox()
    outbox.offer(-2, b"playback-state", delivery="reliable")
    outbox.offer(-1, b"time", delivery="latest")

    async def receive_first() -> bytes:
        return (await outbox.next_frame()).payload

    assert asyncio.run(receive_first()) == b"playback-state"


def test_outbox_discard_removes_pending_subscription_frames() -> None:
    outbox = ConnectionOutbox()
    outbox.offer(7, b"latest", delivery="latest")
    outbox.offer(7, b"reliable", delivery="reliable")
    outbox.offer(8, b"keep", delivery="reliable")

    outbox.discard(7)

    async def drain() -> bytes:
        return (await outbox.next_frame()).payload

    assert asyncio.run(drain()) == b"keep"
    assert outbox.pending_bytes == 0


def test_outbox_clear_drops_pending_without_counting_as_dropped() -> None:
    outbox = ConnectionOutbox()
    outbox.offer(1, b"a" * 50, delivery="reliable")
    outbox.offer(1, b"b" * 50, delivery="reliable")
    outbox.offer(2, b"c" * 50, delivery="latest")
    assert outbox.pending_bytes == 150

    outbox.clear()

    assert outbox.pending_bytes == 0
    assert outbox.dropped_frames == 0

    async def has_no_pending_frame() -> bool:
        with suppress(asyncio.TimeoutError):
            await asyncio.wait_for(outbox.next_frame(), timeout=0.05)
            return False
        return True

    assert asyncio.run(has_no_pending_frame())


def test_outbox_reports_subscription_busy_until_send_completes() -> None:
    outbox = ConnectionOutbox()
    outbox.offer(7, b"frame", delivery="latest")

    async def take() -> bytes:
        frame = await outbox.next_frame()
        assert outbox.is_key_busy(7)
        outbox.complete(7)
        return frame.payload

    assert asyncio.run(take()) == b"frame"
    assert not outbox.is_key_busy(7)


def test_outbox_reliable_overflow_is_reported_to_caller() -> None:
    outbox = ConnectionOutbox(hard_limit_bytes=10)

    assert outbox.offer(1, b"x" * 11, delivery="reliable") == "overflow"
    assert outbox.pending_bytes == 0


def test_publish_message_never_blocks_on_slow_client() -> None:
    port = _free_port()

    async def run() -> tuple[float, bool]:
        server = WebSocketBridgeServer(host="127.0.0.1", port=port)
        server.register_channel(Channel(1, "/camera", "cdr", "pkg/Img", "data", delivery="latest"))
        subscribed = asyncio.Event()
        server.on_subscribe(lambda *_args: subscribed.set())
        await server.start()
        try:
            async with connect(
                f"ws://127.0.0.1:{port}", subprotocols=["foxglove.websocket.v1"]
            ) as websocket:
                await websocket.recv()  # server info
                await websocket.recv()  # advertise
                await websocket.send(
                    json.dumps({"op": "subscribe", "subscriptions": [{"id": 5, "channelId": 1}]})
                )
                await asyncio.wait_for(subscribed.wait(), timeout=2)
                # Do not read from the socket: publish far more than kernel buffers hold.
                begin = asyncio.get_running_loop().time()
                for _ in range(50):
                    await server.publish_message(1, b"z" * 1_000_000, timestamp_ns=1)
                elapsed = asyncio.get_running_loop().time() - begin
                state = server.connections[0]
                return elapsed, state.outbox.pending_bytes <= 2_000_000
        finally:
            await server.stop()

    elapsed, bounded = asyncio.run(run())
    assert elapsed < 1.0, f"publish blocked for {elapsed:.2f}s"
    assert bounded, "latest-wins outbox should hold at most one pending frame per channel"


def test_publish_message_closes_client_on_reliable_overflow() -> None:
    port = _free_port()

    async def run() -> int:
        server = WebSocketBridgeServer(host="127.0.0.1", port=port)
        server.register_channel(Channel(1, "/video", "cdr", "pkg/Video", "data"))
        subscribed = asyncio.Event()
        server.on_subscribe(lambda *_args: subscribed.set())
        await server.start()
        try:
            async with connect(
                f"ws://127.0.0.1:{port}", subprotocols=["foxglove.websocket.v1"]
            ) as websocket:
                await websocket.recv()
                await websocket.recv()
                await websocket.send(
                    json.dumps({"op": "subscribe", "subscriptions": [{"id": 5, "channelId": 1}]})
                )
                await asyncio.wait_for(subscribed.wait(), timeout=2)
                await server.publish_message(1, b"x" * 2_000_000, timestamp_ns=1)
                with pytest.raises(ConnectionClosed) as closed:
                    await websocket.recv()
                assert closed.value.rcvd is not None
                return closed.value.rcvd.code
        finally:
            await server.stop()

    assert asyncio.run(run()) == 1013


def test_channel_is_busy_only_when_every_subscriber_is_busy() -> None:
    port = _free_port()

    async def run() -> tuple[bool, bool]:
        server = WebSocketBridgeServer(host="127.0.0.1", port=port)
        server.register_channel(Channel(1, "/camera", "cdr", "pkg/Img", "data", delivery="latest"))
        both_subscribed = asyncio.Event()

        def on_subscribe(*_args: object) -> None:
            if len(server.get_subscriptions_for_channel(1)) == 2:
                both_subscribed.set()

        server.on_subscribe(on_subscribe)
        await server.start()
        first = await connect(f"ws://127.0.0.1:{port}", subprotocols=["foxglove.websocket.v1"])
        second = await connect(f"ws://127.0.0.1:{port}", subprotocols=["foxglove.websocket.v1"])
        try:
            for websocket in (first, second):
                await websocket.recv()
                await websocket.recv()
                await websocket.send(
                    json.dumps({"op": "subscribe", "subscriptions": [{"id": 1, "channelId": 1}]})
                )
            await asyncio.wait_for(both_subscribed.wait(), timeout=2)
            states = server.connections
            states[0].outbox.offer(1, b"first", delivery="latest")
            one_busy = server.are_all_subscribers_busy(1)
            states[1].outbox.offer(1, b"second", delivery="latest")
            all_busy = server.are_all_subscribers_busy(1)
            for state in states:
                state.outbox.discard(1)
            return one_busy, all_busy
        finally:
            await first.close()
            await second.close()
            await server.stop()

    assert asyncio.run(run()) == (False, True)


def test_publish_message_survives_disconnect_while_publishing() -> None:
    port = _free_port()

    async def run() -> int:
        server = WebSocketBridgeServer(host="127.0.0.1", port=port)
        server.register_channel(Channel(1, "/data", "cdr", "pkg/Msg", "data"))
        both_subscribed = asyncio.Event()

        def _on_subscribe(*_args: object) -> None:
            if len(server.get_subscriptions_for_channel(1)) >= 2:
                both_subscribed.set()

        server.on_subscribe(_on_subscribe)
        await server.start()
        try:
            first = await connect(f"ws://127.0.0.1:{port}", subprotocols=["foxglove.websocket.v1"])
            async with connect(
                f"ws://127.0.0.1:{port}", subprotocols=["foxglove.websocket.v1"]
            ) as second:
                for websocket in (first, second):
                    await websocket.recv()
                    await websocket.recv()
                    await websocket.send(
                        json.dumps(
                            {"op": "subscribe", "subscriptions": [{"id": 1, "channelId": 1}]}
                        )
                    )
                await asyncio.wait_for(both_subscribed.wait(), timeout=2)
                received = 0

                async def read_second() -> None:
                    nonlocal received
                    with suppress(Exception):
                        while True:
                            frame = await second.recv()
                            if isinstance(frame, bytes) and frame[0] == int(
                                BinaryOpCodes.MESSAGE_DATA
                            ):
                                received += 1

                reader = asyncio.create_task(read_second())
                for index in range(200):
                    if index == 20:
                        await first.close()
                    await server.publish_message(1, b"payload", timestamp_ns=index)
                    await asyncio.sleep(0)
                for _ in range(200):
                    if received >= 150:
                        break
                    await asyncio.sleep(0.01)
                reader.cancel()
                return received
        finally:
            await server.stop()

    received = asyncio.run(run())
    assert received >= 150


def test_clear_pending_frames_empties_slow_client_outbox() -> None:
    port = _free_port()

    async def run() -> tuple[int, int]:
        server = WebSocketBridgeServer(host="127.0.0.1", port=port)
        server.register_channel(Channel(1, "/camera", "cdr", "pkg/Img", "data", delivery="latest"))
        subscribed = asyncio.Event()
        server.on_subscribe(lambda *_args: subscribed.set())
        await server.start()
        try:
            async with connect(
                f"ws://127.0.0.1:{port}", subprotocols=["foxglove.websocket.v1"]
            ) as websocket:
                await websocket.recv()  # server info
                await websocket.recv()  # advertise
                await websocket.send(
                    json.dumps({"op": "subscribe", "subscriptions": [{"id": 5, "channelId": 1}]})
                )
                await asyncio.wait_for(subscribed.wait(), timeout=2)
                # Do not read: the sender blocks on the first large frame and the
                # newest frame stays queued in the outbox.
                for _ in range(10):
                    await server.publish_message(1, b"z" * 1_000_000, timestamp_ns=1)
                before = server.connections[0].outbox.pending_bytes
                server.clear_pending_frames()
                after = server.connections[0].outbox.pending_bytes
                return before, after
        finally:
            await server.stop()

    before, after = asyncio.run(run())
    assert before > 0
    assert after == 0


def test_second_client_connect_does_not_duplicate_delivery_or_leak_subscription() -> None:
    port = _free_port()

    async def run() -> tuple[int, int]:
        server = WebSocketBridgeServer(host="127.0.0.1", port=port)
        await server.start()
        try:
            await server.advertise_channel(
                Channel(1, "/lidar_top", "cdr", "std_msgs/msg/String", "string data")
            )
            client1 = WebSocketBridgeClient(f"ws://127.0.0.1:{port}")
            client2 = WebSocketBridgeClient(f"ws://127.0.0.1:{port}")
            received: list[bytes] = []
            client1.on_message(lambda _sub, _ts, data: received.append(data))

            await client1.connect()
            await client1.subscribe("/lidar_top")
            await asyncio.sleep(0.05)
            advertised: list[str] = []
            client1.on_advertised_channel(lambda channel: advertised.append(channel["topic"]))

            await client2.connect()
            await asyncio.sleep(0.05)
            assert advertised == []

            await server.publish_message(1, b"msg1", timestamp_ns=100)
            await asyncio.sleep(0.05)
            before_unsub = len(received)

            await client1.unsubscribe("/lidar_top")
            await asyncio.sleep(0.05)
            received.clear()

            await server.publish_message(1, b"msg2", timestamp_ns=200)
            await asyncio.sleep(0.05)
            after_unsub = len(received)

            await client1.disconnect()
            await client2.disconnect()
            return before_unsub, after_unsub
        finally:
            await server.stop()

    before_unsub, after_unsub = asyncio.run(run())
    assert before_unsub == 1
    assert after_unsub == 0


def test_unadvertise_ends_subscriptions_to_the_channel() -> None:
    async def run() -> tuple[dict[int, int], list[tuple[int, int]]]:
        endpoint = WebSocketBridgeEndpoint(name="test")
        ended: list[tuple[int, int]] = []
        endpoint.on_unsubscribe(lambda _state, sub_id, channel: ended.append((sub_id, channel)))
        websocket = AsyncMock()
        state = ConnectionState(websocket=websocket)
        state.subscriptions.update({7: 1, 8: 2})
        endpoint._connections[websocket] = state
        await endpoint.unadvertise([1])
        return state.subscriptions, ended

    subscriptions, ended = asyncio.run(run())
    assert subscriptions == {8: 2}
    assert ended == [(7, 1)]


def test_unadvertise_keeps_subscription_that_reuses_an_id_during_a_callback() -> None:
    async def run() -> dict[int, int]:
        endpoint = WebSocketBridgeEndpoint(name="test")
        websocket = AsyncMock()
        state = ConnectionState(websocket=websocket)
        state.subscriptions.update({7: 1, 8: 1})
        endpoint._connections[websocket] = state

        def reuse_id(_state: ConnectionState, subscription_id: int, _channel_id: int) -> None:
            if subscription_id == 7:
                state.subscriptions[8] = 2

        endpoint.on_unsubscribe(reuse_id)
        await endpoint.unadvertise([1])
        return state.subscriptions

    assert asyncio.run(run()) == {8: 2}


def test_unadvertise_keeps_other_clients_subscription_made_during_a_callback() -> None:
    async def run() -> tuple[dict[int, int], list[int]]:
        endpoint = WebSocketBridgeEndpoint(name="test")
        first = ConnectionState(websocket=AsyncMock())
        second = ConnectionState(websocket=AsyncMock())
        first.subscriptions[7] = 1
        second.subscriptions[8] = 1
        for state in (first, second):
            endpoint._connections[state.websocket] = state
        ended: list[int] = []

        def subscribe_again(state: ConnectionState, subscription_id: int, _channel: int) -> None:
            ended.append(subscription_id)
            if state is first:
                second.subscriptions[9] = 1

        endpoint.on_unsubscribe(subscribe_again)
        await endpoint.unadvertise([1])
        return second.subscriptions, ended

    assert asyncio.run(run()) == ({9: 1}, [7, 8])


def test_outbox_pending_latest_frame_does_not_overflow_reliable_frames() -> None:
    outbox = ConnectionOutbox(hard_limit_bytes=100)
    outbox.offer(2, b"i" * 1000, delivery="latest")

    assert outbox.offer(1, b"tf", delivery="reliable") == "queued"
    assert outbox.dropped_frames == 0
    assert outbox.offer(1, b"x" * 99, delivery="reliable") == "overflow"


def test_outbox_skip_busy_keys_sends_other_keys_while_one_is_in_flight() -> None:
    outbox = ConnectionOutbox()
    outbox.offer(2, b"image-1", delivery="latest")
    outbox.offer(1, b"tf-1", delivery="reliable")
    outbox.offer(1, b"tf-2", delivery="reliable")

    async def run() -> list[bytes]:
        first = await outbox.next_frame(skip_busy_keys=True)
        second = await outbox.next_frame(skip_busy_keys=True)
        outbox.offer(2, b"image-2", delivery="latest")
        waiting = asyncio.ensure_future(outbox.next_frame(skip_busy_keys=True))
        await asyncio.sleep(0)
        assert not waiting.done()
        outbox.complete(1)
        third = await asyncio.wait_for(waiting, 1)
        return [first.payload, second.payload, third.payload]

    assert asyncio.run(run()) == [b"tf-1", b"image-1", b"tf-2"]


class _FakeMultiplexedConnection(StreamMultiplexedConnection):
    """Records sends; frames for ``blocked_key`` wait until ``unblock`` is set."""

    def __init__(self, blocked_key: int) -> None:
        self.blocked_key = blocked_key
        self.unblock = asyncio.Event()
        self.incoming: asyncio.Queue[str | bytes | None] = asyncio.Queue()
        self.control: list[str | bytes] = []
        self.stream_frames: list[tuple[int, bytes]] = []
        self.released: list[int] = []
        self.closed: list[tuple[int, str]] = []
        self.send_error: Exception | None = None
        self.remote_address = ("127.0.0.1", 1)

    async def send(self, message: str | bytes) -> None:
        self.control.append(message)

    async def send_on_stream(self, key: int, frame: bytes) -> None:
        if self.send_error is not None:
            raise self.send_error
        if key == self.blocked_key:
            await self.unblock.wait()
        self.stream_frames.append((key, frame))

    def release_stream(self, key: int) -> None:
        self.released.append(key)
        self.unblock.set()

    async def close(self, code: int = 1000, reason: str = "") -> None:
        self.closed.append((code, reason))
        self.incoming.put_nowait(None)

    def __aiter__(self) -> "_FakeMultiplexedConnection":
        return self

    async def __anext__(self) -> str | bytes:
        item = await self.incoming.get()
        if item is None:
            raise ConnectionClosed(None, None)
        return item


async def _wait_for(predicate: Callable[[], bool]) -> None:
    for _ in range(200):
        if predicate():
            return
        await asyncio.sleep(0.005)
    raise AssertionError("condition not reached")


def test_multiplexed_connection_sends_other_subscriptions_while_one_is_blocked() -> None:
    async def run() -> _FakeMultiplexedConnection:
        endpoint = WebSocketBridgeEndpoint()
        endpoint.register_channel(Channel(1, "/tf", "json", "tf", ""))
        endpoint.register_channel(Channel(2, "/CAM_FRONT", "json", "img", "", delivery="latest"))
        connection = _FakeMultiplexedConnection(blocked_key=20)
        handler = asyncio.create_task(endpoint.handle_connection(connection))
        connection.incoming.put_nowait(
            json.dumps(
                {
                    "op": "subscribe",
                    "subscriptions": [{"id": 20, "channelId": 2}, {"id": 10, "channelId": 1}],
                }
            )
        )
        await _wait_for(lambda: len(endpoint.get_subscriptions_for_channel(1)) == 1)
        await endpoint.publish_message(2, b"image", timestamp_ns=1)
        await endpoint.publish_message(1, b"tf", timestamp_ns=2)
        await _wait_for(lambda: len(connection.stream_frames) == 1)
        assert connection.stream_frames[0][0] == 10

        connection.incoming.put_nowait(json.dumps({"op": "unsubscribe", "subscriptionIds": [20]}))
        await _wait_for(lambda: connection.released == [20])
        await connection.close()
        await handler
        return connection

    connection = asyncio.run(run())
    assert json.loads(connection.control[0])["op"] == "serverInfo"


def test_multiplexed_unsubscribe_drops_in_flight_frame_before_id_reuse() -> None:
    async def run() -> list[tuple[int, bytes]]:
        endpoint = WebSocketBridgeEndpoint()
        endpoint.register_channel(Channel(1, "/CAM_FRONT", "json", "img", ""))
        endpoint.register_channel(Channel(2, "/CAM_BACK", "json", "img", ""))
        connection = _FakeMultiplexedConnection(blocked_key=20)
        handler = asyncio.create_task(endpoint.handle_connection(connection))
        connection.incoming.put_nowait(
            json.dumps({"op": "subscribe", "subscriptions": [{"id": 20, "channelId": 1}]})
        )
        await _wait_for(lambda: len(endpoint.get_subscriptions_for_channel(1)) == 1)
        await endpoint.publish_message(1, b"front", timestamp_ns=1)
        state = endpoint.connections[0]
        await _wait_for(lambda: 20 in state.stream_sends)

        connection.incoming.put_nowait(json.dumps({"op": "unsubscribe", "subscriptionIds": [20]}))
        connection.incoming.put_nowait(
            json.dumps({"op": "subscribe", "subscriptions": [{"id": 20, "channelId": 2}]})
        )
        await _wait_for(lambda: len(endpoint.get_subscriptions_for_channel(2)) == 1)
        await endpoint.publish_message(2, b"back", timestamp_ns=2)
        await _wait_for(lambda: len(connection.stream_frames) >= 1)
        await asyncio.sleep(0.01)
        await connection.close()
        await handler
        return connection.stream_frames

    frames = asyncio.run(run())
    assert [payload[-4:] for _, payload in frames] == [b"back"]


def test_subscribe_rejects_negative_subscription_id() -> None:
    async def run() -> tuple[dict[int, int], list[str | bytes]]:
        endpoint = WebSocketBridgeEndpoint()
        endpoint.register_channel(Channel(1, "/tf", "json", "tf", ""))
        connection = _FakeMultiplexedConnection(blocked_key=-100)
        handler = asyncio.create_task(endpoint.handle_connection(connection))
        connection.incoming.put_nowait(
            json.dumps(
                {
                    "op": "subscribe",
                    "subscriptions": [{"id": -3, "channelId": 1}, {"id": 4, "channelId": 1}],
                }
            )
        )
        await _wait_for(lambda: len(endpoint.get_subscriptions_for_channel(1)) == 1)
        subscriptions = dict(endpoint.connections[0].subscriptions)
        await connection.close()
        await handler
        return subscriptions, connection.control

    subscriptions, control = asyncio.run(run())
    assert subscriptions == {4: 1}
    assert any("Invalid subscription id -3" in str(message) for message in control)


@pytest.mark.parametrize(
    ("error", "expected_close"),
    [(ConnectionClosed(None, None), []), (OSError("boom"), [(1011, "Playback sender failed")])],
)
def test_multiplexed_send_errors_complete_the_frame(
    error: Exception, expected_close: list[tuple[int, str]]
) -> None:
    async def run() -> list[tuple[int, str]]:
        endpoint = WebSocketBridgeEndpoint()
        endpoint.register_channel(Channel(1, "/tf", "json", "tf", ""))
        connection = _FakeMultiplexedConnection(blocked_key=-100)
        connection.send_error = error
        handler = asyncio.create_task(endpoint.handle_connection(connection))
        connection.incoming.put_nowait(
            json.dumps({"op": "subscribe", "subscriptions": [{"id": 10, "channelId": 1}]})
        )
        await _wait_for(lambda: len(endpoint.get_subscriptions_for_channel(1)) == 1)
        await endpoint.publish_message(1, b"tf")
        state = endpoint.connections[0]
        await _wait_for(lambda: not state.outbox.is_key_busy(10))
        closed_by_sender = list(connection.closed)
        if not connection.closed:
            await connection.close()
        await handler
        return closed_by_sender

    assert asyncio.run(run()) == expected_close


def test_multiplexed_sends_in_flight_are_cancelled_when_client_leaves() -> None:
    async def run() -> int:
        endpoint = WebSocketBridgeEndpoint()
        endpoint.register_channel(Channel(1, "/CAM_FRONT", "json", "img", "", delivery="latest"))
        connection = _FakeMultiplexedConnection(blocked_key=10)
        handler = asyncio.create_task(endpoint.handle_connection(connection))
        connection.incoming.put_nowait(
            json.dumps({"op": "subscribe", "subscriptions": [{"id": 10, "channelId": 1}]})
        )
        await _wait_for(lambda: len(endpoint.get_subscriptions_for_channel(1)) == 1)
        await endpoint.publish_message(1, b"image")
        state = endpoint.connections[0]
        await _wait_for(lambda: state.outbox.is_key_busy(10) and not state.outbox.pending_bytes)
        await connection.close()
        await asyncio.wait_for(handler, 1)
        return len(connection.stream_frames)

    assert asyncio.run(run()) == 0
