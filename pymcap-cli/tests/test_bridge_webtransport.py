from __future__ import annotations

import asyncio
import hashlib
import io
import json
import logging
import socket
import ssl
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

pytest.importorskip("aiopquic")

import websockets
from platformdirs import user_cache_path
from pymcap_cli.cmd._roscompress import RoscompressConfig
from pymcap_cli.cmd.bridge import proxy as proxy_module
from pymcap_cli.cmd.bridge._proxy_transforms import ProxyConfig
from pymcap_cli.cmd.bridge._webtransport import (
    WebTransportOptions,
    create_webtransport_listener,
    create_webtransport_options,
    create_webtransport_url,
)
from pymcap_cli.cmd.bridge.proxy import BridgeProxy
from rich.console import Console
from rich.logging import RichHandler
from robo_ws_bridge import WebSocketBridgeServer
from robo_ws_bridge.server import Channel
from robo_ws_bridge.webtransport import (
    WebTransportCertificate,
    WebTransportListener,
    WebTransportSession,
    connect_webtransport,
    create_self_signed_certificate,
)
from websockets.typing import Subprotocol

if TYPE_CHECKING:
    from collections.abc import Callable


def test_create_webtransport_options_is_none_when_disabled() -> None:
    assert (
        create_webtransport_options(is_enabled=False, port=None, certfile=None, keyfile=None)
        is None
    )


def test_create_webtransport_options_defaults_to_cached_self_signed_certificate() -> None:
    options = create_webtransport_options(is_enabled=True, port=None, certfile=None, keyfile=None)

    assert options == WebTransportOptions(certificate_dir=user_cache_path("pymcap-cli"))
    assert options.resolve_port(8765) == 8765


def test_create_webtransport_options_keeps_certificate_pair() -> None:
    options = create_webtransport_options(
        is_enabled=True, port=4433, certfile=Path("cert.pem"), keyfile=Path("key.pem")
    )

    assert options == WebTransportOptions(4433, Path("cert.pem"), Path("key.pem"))
    assert options.resolve_port(8765) == 4433


@pytest.mark.parametrize(
    ("is_enabled", "port", "certfile", "keyfile", "message"),
    [
        (False, 4433, None, None, "conflict with --no-webtransport"),
        (False, None, Path("cert.pem"), Path("key.pem"), "conflict with --no-webtransport"),
        (True, 0, None, None, r"\[1, 65535\]"),
        (True, 65536, None, None, r"\[1, 65535\]"),
        (True, None, Path("cert.pem"), None, "given together"),
        (True, 4433, None, Path("key.pem"), "given together"),
    ],
)
def test_create_webtransport_options_rejects_invalid_combinations(
    is_enabled: bool,
    port: int | None,
    certfile: Path | None,
    keyfile: Path | None,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        create_webtransport_options(
            is_enabled=is_enabled, port=port, certfile=certfile, keyfile=keyfile
        )


async def _unused_handler(_session: WebTransportSession) -> None:
    return None


def test_create_webtransport_listener_loads_certificate_files(tmp_path: Path) -> None:
    certificate = create_self_signed_certificate(["localhost"])
    certfile = tmp_path / "cert.pem"
    keyfile = tmp_path / "key.pem"
    certfile.write_bytes(certificate.certificate_pem)
    keyfile.write_bytes(certificate.private_key_pem)

    listener = create_webtransport_listener(
        _unused_handler,
        host="127.0.0.1",
        websocket_port=8765,
        options=WebTransportOptions(port=4433, certfile=certfile, keyfile=keyfile),
    )

    assert listener is not None
    assert listener.port == 4433
    assert listener.certificate == certificate


def test_create_webtransport_listener_reports_unreadable_certificate(tmp_path: Path) -> None:
    options = WebTransportOptions(
        certfile=tmp_path / "missing-cert.pem", keyfile=tmp_path / "missing-key.pem"
    )

    with pytest.raises(ValueError, match="cannot load --webtransport-cert"):
        create_webtransport_listener(
            _unused_handler, host="127.0.0.1", websocket_port=8765, options=options
        )


def test_create_webtransport_listener_keeps_self_signed_certificate_across_restarts(
    tmp_path: Path,
) -> None:
    options = WebTransportOptions(certificate_dir=tmp_path)

    first = create_webtransport_listener(
        _unused_handler, host="127.0.0.1", websocket_port=8765, options=options
    )
    second = create_webtransport_listener(
        _unused_handler, host="127.0.0.1", websocket_port=8765, options=options
    )

    assert first is not None
    assert second is not None
    assert first.port == 8765
    assert second.certificate.sha256 == first.certificate.sha256


def test_create_webtransport_listener_serves_websocket_only_without_dependencies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setitem(sys.modules, "robo_ws_bridge.webtransport", None)
    caplog.set_level(logging.INFO)

    listener = create_webtransport_listener(
        _unused_handler,
        host="127.0.0.1",
        websocket_port=8765,
        options=WebTransportOptions(certificate_dir=tmp_path),
    )

    assert listener is None
    assert "Serving WebSocket only" in caplog.text
    assert "uvx 'pymcap-cli[bridge-proxy,webtransport]'" in caplog.text
    output = io.StringIO()
    handler = RichHandler(console=Console(file=output, width=1000), markup=True)
    handler.emit(caplog.records[-1])
    assert "uvx 'pymcap-cli[bridge-proxy,webtransport]'" in output.getvalue()


def test_create_webtransport_url_pins_self_signed_certificate() -> None:
    certificate = create_self_signed_certificate()
    der = ssl.PEM_cert_to_DER_cert(certificate.certificate_pem.decode())

    assert create_webtransport_url("https://localhost:8766", certificate) == (
        f"https://localhost:8766/#sha256={hashlib.sha256(der).hexdigest()}"
    )


def test_create_webtransport_url_omits_hash_browsers_would_reject(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(WebTransportCertificate, "needs_browser_pin", False)

    assert create_webtransport_url("https://localhost:8766", create_self_signed_certificate()) == (
        "https://localhost:8766/"
    )


def test_bridge_proxy_serves_downstream_over_webtransport(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    output = io.StringIO()
    monkeypatch.setattr(proxy_module, "console", Console(file=output, width=40))

    async def run() -> list[str]:
        upstream = WebSocketBridgeServer(host="127.0.0.1", port=_free_port())
        upstream.register_channel(Channel(1, "/CAM_FRONT/image_rect_compressed", "raw", "img", ""))
        await upstream.start()
        bridge = BridgeProxy(
            upstream_url=f"ws://127.0.0.1:{upstream._port}",
            listen_host="127.0.0.1",
            listen_port=_free_port(),
            config=ProxyConfig(
                transform=RoscompressConfig(image_format="none", pointcloud=False),
                transform_queue_size=1,
                throttle_hz=0,
                max_message_size=1_048_576,
            ),
            webtransport=WebTransportOptions(certificate_dir=tmp_path),
        )
        running = asyncio.create_task(bridge.start())
        try:
            for _ in range(1000):
                if bridge.webtransport_listener is not None and bridge._channels:
                    break
                await asyncio.sleep(0.01)
            listener = bridge.webtransport_listener
            assert listener is not None
            assert listener.port == bridge.listen_port
            assert listener._max_message_size == 1_048_576
            certificate_file = tmp_path / "server.pem"
            certificate_file.write_bytes(listener.certificate.certificate_pem)
            session = await connect_webtransport(
                f"https://127.0.0.1:{listener.port}/", certificate_file=certificate_file
            )
            try:
                messages = [json.loads(await session.recv()) for _ in range(2)]
            finally:
                await session.close()
            # Loopback by address: Chrome's WebTransport tries only ::1 for localhost.
            assert (
                "https://digitalis.marko.im/?ds=foxglove-websocket&ds.url="
                f"https%3A%2F%2F127.0.0.1%3A{listener.port}%2F"
                f"%23sha256%3D{listener.certificate.sha256}"
            ) in output.getvalue().split()
            return [messages[0]["op"], messages[1]["channels"][0]["topic"]]
        finally:
            await bridge.stop()
            running.cancel()
            await upstream.stop()

    assert asyncio.run(asyncio.wait_for(run(), 20)) == [
        "serverInfo",
        "/CAM_FRONT/image_rect_compressed",
    ]


@pytest.mark.parametrize(
    ("needs_browser_pin", "expected"), [(True, "127.0.0.1"), (False, "localhost")]
)
def test_bridge_proxy_link_keeps_localhost_for_a_trusted_certificate(
    monkeypatch: pytest.MonkeyPatch, needs_browser_pin: bool, expected: str
) -> None:
    output = io.StringIO()
    monkeypatch.setattr(proxy_module, "console", Console(file=output, width=40))
    monkeypatch.setattr(WebTransportCertificate, "needs_browser_pin", needs_browser_pin)
    bridge = BridgeProxy(
        upstream_url="ws://127.0.0.1:1",
        listen_host="localhost",
        listen_port=8766,
        config=ProxyConfig(
            transform=RoscompressConfig(image_format="none", pointcloud=False),
            transform_queue_size=1,
            throttle_hz=0,
            max_message_size=None,
        ),
    )

    async def ignore(_session: WebTransportSession) -> None:
        return

    bridge.webtransport_listener = WebTransportListener(ignore, host="localhost", port=8766)

    bridge._print_links()

    assert f"ds.url=https%3A%2F%2F{expected}%3A8766%2F" in output.getvalue()


def test_bridge_proxy_serves_websocket_when_webtransport_port_is_taken(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    async def run() -> str:
        upstream = WebSocketBridgeServer(host="127.0.0.1", port=_free_port())
        await upstream.start()
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as taken:
            taken.bind(("127.0.0.1", 0))
            bridge = BridgeProxy(
                upstream_url=f"ws://127.0.0.1:{upstream._port}",
                listen_host="127.0.0.1",
                listen_port=_free_port(),
                config=ProxyConfig(
                    transform=RoscompressConfig(image_format="none", pointcloud=False),
                    transform_queue_size=1,
                    throttle_hz=0,
                    max_message_size=None,
                ),
                webtransport=WebTransportOptions(
                    port=int(taken.getsockname()[1]), certificate_dir=tmp_path
                ),
            )
            running = asyncio.create_task(bridge.start())
            try:
                for _ in range(1000):
                    if bridge.downstream_server._server is not None or running.done():
                        break
                    await asyncio.sleep(0.01)
                assert not running.done()
                assert "Serving WebSocket only" in caplog.text
                assert bridge.webtransport_listener is None
                async with websockets.connect(
                    f"ws://127.0.0.1:{bridge.listen_port}",
                    subprotocols=[Subprotocol("foxglove.websocket.v1")],
                ) as client:
                    return json.loads(await client.recv())["op"]
            finally:
                await bridge.stop()
                running.cancel()
                await upstream.stop()

    assert asyncio.run(asyncio.wait_for(run(), 20)) == "serverInfo"


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


async def _wait_for(condition: Callable[[], object]) -> None:
    for _ in range(1000):
        if condition():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("condition not reached")


def test_bridge_proxy_moves_a_websocket_client_to_webtransport(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)

    async def run() -> None:
        upstream = WebSocketBridgeServer(host="127.0.0.1", port=_free_port())
        upstream.register_channel(Channel(1, "/tf", "raw", "tf", ""))
        await upstream.start()
        bridge = BridgeProxy(
            upstream_url=f"ws://127.0.0.1:{upstream._port}",
            listen_host="127.0.0.1",
            listen_port=_free_port(),
            config=ProxyConfig(
                transform=RoscompressConfig(image_format="none", pointcloud=False),
                transform_queue_size=1,
                throttle_hz=0,
                max_message_size=1_048_576,
            ),
            webtransport=WebTransportOptions(certificate_dir=tmp_path),
        )
        running = asyncio.create_task(bridge.start())
        try:
            await _wait_for(lambda: bridge._channels)
            listener = bridge.webtransport_listener
            assert listener is not None
            certificate_file = tmp_path / "server.pem"
            certificate_file.write_bytes(listener.certificate.certificate_pem)
            async with websockets.connect(
                f"ws://127.0.0.1:{bridge.listen_port}",
                subprotocols=[Subprotocol("foxglove.websocket.v1")],
            ) as client:
                info = json.loads(await client.recv())
                assert info["metadata"]["webtransport.port"] == str(listener.port)
                assert info["metadata"]["webtransport.sha256"] == listener.certificate.sha256
                await client.send(
                    json.dumps({"op": "subscribe", "subscriptions": [{"id": 0, "channelId": 1}]})
                )
                await _wait_for(lambda: upstream.get_subscriptions_for_channel(1))
                upstream_subscriptions = upstream.get_subscriptions_for_channel(1)
                session = await connect_webtransport(
                    f"https://127.0.0.1:{listener.port}/", certificate_file=certificate_file
                )
                received: list[tuple[int, bool]] = []

                async def publish() -> None:
                    for index in range(300):
                        await upstream.publish_message(1, b"x" * 2000, timestamp_ns=index)
                        await asyncio.sleep(0.001)

                publishing = asyncio.create_task(publish())
                await asyncio.sleep(0.05)
                moved_info = json.loads(await session.recv())
                assert moved_info["sessionId"] == info["sessionId"]
                await client.send(
                    json.dumps(
                        {
                            "op": "moveConnection",
                            "token": moved_info["metadata"]["webtransport.token"],
                        }
                    )
                )
                async for message in client:
                    if message == json.dumps({"op": "connectionMoved"}):
                        break
                    if isinstance(message, bytes):
                        received.append((int.from_bytes(message[5:13], "little"), False))
                while len(received) < 300:
                    message = await session.recv()
                    if isinstance(message, bytes):
                        received.append((int.from_bytes(message[5:13], "little"), True))
                await publishing
                assert [index for index, _ in received] == list(range(300))
                assert received[0][1] is False
                assert received[-1][1] is True
                # The robot's subscription went on without a gap.
                assert upstream.get_subscriptions_for_channel(1) == upstream_subscriptions
                await session.close()
        finally:
            await bridge.stop()
            running.cancel()
            await upstream.stop()

    asyncio.run(asyncio.wait_for(run(), 20))
    connected = [
        record.getMessage()
        for record in caplog.records
        if record.getMessage().startswith("Proxy client connected")
    ]
    assert [message.split(":")[0] for message in connected] == [
        "Proxy client connected over WebSocket",
        "Proxy client connected over WebTransport",
    ]
