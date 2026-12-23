"""Tests for the Foxglove bridge protocol over WebTransport."""

import asyncio
import datetime
import ipaddress
import json
import socket
import struct
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import TYPE_CHECKING, cast

import pytest

pytest.importorskip("aiopquic")

from aiopquic.quic.events import (
    QuicEvent,
    WebTransportNewStream,
    WebTransportSessionClosed,
    WebTransportStreamDataReceived,
    WebTransportStreamReset,
)
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, rsa
from cryptography.x509.oid import NameOID
from robo_ws_bridge import WebSocketBridgeClient, WebSocketBridgeEndpoint
from robo_ws_bridge._webtransport_certificate import certificate_server_name
from robo_ws_bridge.server import Channel
from robo_ws_bridge.webtransport import (
    RecordReader,
    WebTransportBridgeServer,
    WebTransportCertificate,
    WebTransportClosed,
    WebTransportListener,
    WebTransportSession,
    connect_webtransport,
    create_self_signed_certificate,
    encode_control_record,
    encode_stream_record,
    load_certificate,
    load_or_create_self_signed_certificate,
)
from robo_ws_bridge.ws_types import BinaryOpCodes

if TYPE_CHECKING:
    from aiopquic.asyncio.webtransport import WebTransportSession as QuicSession

# ---- framing ----


def test_encode_control_record_frames_text_and_binary() -> None:
    assert encode_control_record("hi") == b"\x01\x02\x00\x00\x00hi"
    assert encode_control_record(b"\x07") == b"\x02\x01\x00\x00\x00\x07"


def test_encode_stream_record_prefixes_length() -> None:
    assert encode_stream_record(b"abc") == b"\x03\x00\x00\x00abc"


def test_record_reader_reassembles_records_split_across_chunks() -> None:
    reader = RecordReader(is_control=True)
    data = encode_control_record('{"op":"x"}') + encode_control_record(b"\x01\x02")

    assert reader.feed(data[:3]) == []
    assert reader.feed(data[3:]) == ['{"op":"x"}', b"\x01\x02"]


def test_record_reader_reads_stream_records() -> None:
    reader = RecordReader(is_control=False)

    assert reader.feed(memoryview(encode_stream_record(b"a") + encode_stream_record(b"bc"))) == [
        b"a",
        b"bc",
    ]


def test_record_reader_rejects_unknown_kind() -> None:
    with pytest.raises(ValueError, match="kind 9"):
        RecordReader(is_control=True).feed(b"\x09\x00\x00\x00\x00")


def test_record_reader_rejects_oversized_record() -> None:
    with pytest.raises(ValueError, match="exceeds the limit"):
        RecordReader(is_control=False).feed(struct.pack("<I", 1 << 30))


def test_record_reader_rejects_record_over_configured_limit() -> None:
    reader = RecordReader(is_control=True, max_record_bytes=4)
    assert reader.feed(encode_control_record(b"four")) == [b"four"]
    with pytest.raises(ValueError, match="exceeds the limit"):
        reader.feed(struct.pack("<BI", 2, 5))


def test_webtransport_closed_describes_reason() -> None:
    assert str(WebTransportClosed("peer left")) == "WebTransport session closed: peer left"


# ---- certificates ----


def test_create_self_signed_certificate_is_browser_pinnable() -> None:
    certificate = create_self_signed_certificate(["robot.local", "10.0.0.7"])
    parsed = x509.load_pem_x509_certificate(certificate.certificate_pem)

    assert parsed.not_valid_after_utc - parsed.not_valid_before_utc <= datetime.timedelta(days=14)
    assert certificate.not_valid_after == parsed.not_valid_after_utc
    key = serialization.load_pem_private_key(certificate.private_key_pem, password=None)
    assert isinstance(key, ec.EllipticCurvePrivateKey)
    assert certificate.sha256 == parsed.fingerprint(hashes.SHA256()).hex()
    names = parsed.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
    assert names.get_values_for_type(x509.DNSName) == ["robot.local"]
    assert names.get_values_for_type(x509.IPAddress) == [ipaddress.ip_address("10.0.0.7")]


@pytest.mark.parametrize(
    ("days", "is_self_signed", "key", "expected"),
    [
        (14, True, ec.generate_private_key(ec.SECP256R1()), True),
        (15, True, ec.generate_private_key(ec.SECP256R1()), False),
        (6, False, ec.generate_private_key(ec.SECP256R1()), False),
        (14, True, ec.generate_private_key(ec.SECP384R1()), False),
        (14, True, rsa.generate_private_key(public_exponent=65537, key_size=2048), False),
    ],
    ids=["short-lived", "long-lived", "ca-issued", "p384", "rsa"],
)
def test_certificate_needs_browser_pin(
    days: int,
    is_self_signed: bool,
    key: ec.EllipticCurvePrivateKey | rsa.RSAPrivateKey,
    expected: bool,
) -> None:
    subject = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "robot.local")])
    issuer = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "Example CA")])
    start = datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc)
    parsed = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(subject if is_self_signed else issuer)
        .public_key(key.public_key())
        .serial_number(1)
        .not_valid_before(start)
        .not_valid_after(start + datetime.timedelta(days=days))
        .sign(key, hashes.SHA256())
    )
    certificate = WebTransportCertificate(
        certificate_pem=parsed.public_bytes(serialization.Encoding.PEM), private_key_pem=b""
    )

    assert certificate.needs_browser_pin is expected


def test_load_certificate_round_trips_pem(tmp_path: Path) -> None:
    created = create_self_signed_certificate()
    (tmp_path / "cert.pem").write_bytes(created.certificate_pem)
    (tmp_path / "key.pem").write_bytes(created.private_key_pem)

    assert load_certificate(tmp_path / "cert.pem", tmp_path / "key.pem") == created


def test_load_certificate_rejects_key_of_another_certificate(tmp_path: Path) -> None:
    (tmp_path / "cert.pem").write_bytes(create_self_signed_certificate().certificate_pem)
    (tmp_path / "key.pem").write_bytes(create_self_signed_certificate().private_key_pem)

    with pytest.raises(ValueError, match="does not match"):
        load_certificate(tmp_path / "cert.pem", tmp_path / "key.pem")


def test_load_or_create_self_signed_certificate_replaces_mismatched_pair(tmp_path: Path) -> None:
    first = create_self_signed_certificate()
    second = create_self_signed_certificate()
    (tmp_path / "webtransport.pem").write_bytes(second.private_key_pem + first.certificate_pem)

    certificate = load_or_create_self_signed_certificate(tmp_path)

    assert certificate.sha256 not in {first.sha256, second.sha256}


def test_load_or_create_self_signed_certificate_reuses_stored_certificate(
    tmp_path: Path,
) -> None:
    created = load_or_create_self_signed_certificate(tmp_path / "cache")

    assert load_or_create_self_signed_certificate(tmp_path / "cache") == created
    assert (tmp_path / "cache" / "webtransport.pem").stat().st_mode & 0o777 == 0o600


def test_load_or_create_self_signed_certificate_renews_before_expiry(tmp_path: Path) -> None:
    created = load_or_create_self_signed_certificate(tmp_path)

    renewed = load_or_create_self_signed_certificate(
        tmp_path, min_remaining=datetime.timedelta(days=14)
    )

    assert renewed.sha256 != created.sha256


def test_load_or_create_self_signed_certificate_replaces_unreadable_files(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    (tmp_path / "webtransport.pem").write_bytes(b"not a key or certificate")

    certificate = load_or_create_self_signed_certificate(tmp_path)

    assert (tmp_path / "webtransport.pem").read_bytes() == (
        certificate.private_key_pem + certificate.certificate_pem
    )
    assert "Replacing unreadable WebTransport certificate" in caplog.text


def _certificate_pem(name: x509.Name, alternative_names: list[x509.GeneralName]) -> bytes:
    key = ec.generate_private_key(ec.SECP256R1())
    now = datetime.datetime.now(datetime.timezone.utc)
    builder = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(1)
        .not_valid_before(now)
        .not_valid_after(now + datetime.timedelta(days=1))
    )
    if alternative_names:
        builder = builder.add_extension(
            x509.SubjectAlternativeName(alternative_names), critical=False
        )
    return builder.sign(key, hashes.SHA256()).public_bytes(serialization.Encoding.PEM)


def test_certificate_server_name_prefers_dns_name_then_common_name() -> None:
    common_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "robot")])
    ip_only = [x509.IPAddress(ipaddress.ip_address("10.0.0.7"))]

    assert certificate_server_name(_certificate_pem(common_name, [x509.DNSName("a.local")])) == (
        "a.local"
    )
    assert certificate_server_name(_certificate_pem(common_name, ip_only)) == "robot"
    assert certificate_server_name(_certificate_pem(common_name, [])) == "robot"
    with pytest.raises(ValueError, match="names no server"):
        certificate_server_name(_certificate_pem(x509.Name([]), ip_only))


def test_listener_certificate_names_include_bound_host() -> None:
    listener = WebTransportListener(_close_at_once, host="10.1.2.3")

    certificate = x509.load_pem_x509_certificate(listener.certificate.certificate_pem)
    names = certificate.extensions.get_extension_for_class(x509.SubjectAlternativeName).value

    assert ipaddress.ip_address("10.1.2.3") in names.get_values_for_type(x509.IPAddress)


# ---- end to end over picoquic ----


def _free_udp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


async def _close_at_once(session: WebTransportSession) -> None:
    del session


def _endpoint() -> WebSocketBridgeEndpoint:
    endpoint = WebSocketBridgeEndpoint(name="wt-test", capabilities=["time"])
    endpoint.register_channel(Channel(1, "/tf", "json", "tf", "", delivery="reliable"))
    endpoint.register_channel(
        Channel(2, "/CAM_FRONT/image_rect_compressed", "json", "img", "", delivery="latest")
    )
    return endpoint


def _write_certificate(listener: WebTransportListener, tmp_path: Path) -> Path:
    path = tmp_path / "server.pem"
    path.write_bytes(listener.certificate.certificate_pem)
    return path


async def _receive_json(session: WebTransportSession) -> dict[str, object]:
    message = await asyncio.wait_for(session.recv(), 5)
    assert isinstance(message, str)
    return json.loads(message)


async def _wait_for(condition: Callable[[], object]) -> None:
    for _ in range(500):
        if condition():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("condition not reached")


def test_session_speaks_foxglove_protocol_over_webtransport(tmp_path: Path) -> None:
    async def run() -> None:
        endpoint = _endpoint()
        server = WebTransportBridgeServer(endpoint, port=_free_udp_port())
        await server.start()
        try:
            session = await connect_webtransport(
                f"https://127.0.0.1:{server.port}/",
                certificate_file=_write_certificate(server, tmp_path),
            )
            assert session.remote_address == ("127.0.0.1", server.port)
            assert (await _receive_json(session))["name"] == "wt-test"
            advertise = await _receive_json(session)
            assert [channel["topic"] for channel in advertise["channels"]] == [
                "/tf",
                "/CAM_FRONT/image_rect_compressed",
            ]
            await session.send(
                json.dumps({"op": "subscribe", "subscriptions": [{"id": 7, "channelId": 1}]})
            )
            await _wait_for(lambda: endpoint.get_subscriptions_for_channel(1))
            await endpoint.publish_message(1, b"payload", timestamp_ns=42)
            frame = await asyncio.wait_for(session.recv(), 5)
            assert frame == struct.pack("<BIQ", int(BinaryOpCodes.MESSAGE_DATA), 7, 42) + b"payload"
            await session.close()
            await session.close()
            with pytest.raises(WebTransportClosed):
                await session.recv()
        finally:
            await server.stop()

    asyncio.run(run())


def test_large_frame_does_not_delay_small_frames_of_other_subscriptions(tmp_path: Path) -> None:
    async def run() -> list[str]:
        endpoint = _endpoint()
        server = WebTransportBridgeServer(endpoint, port=_free_udp_port())
        await server.start()
        arrivals: list[str] = []
        client = WebSocketBridgeClient(
            f"https://127.0.0.1:{server.port}/",
            certificate_file=_write_certificate(server, tmp_path),
        )
        client.on_message(lambda channel, _ts, _payload: arrivals.append(channel["topic"]))
        try:
            await client.connect()
            await _wait_for(lambda: len(client.channels) == 2)
            await client.subscribe("/CAM_FRONT/image_rect_compressed")
            await client.subscribe("/tf")
            await _wait_for(
                lambda: (
                    endpoint.get_subscriptions_for_channel(1)
                    and endpoint.get_subscriptions_for_channel(2)
                )
            )
            # Larger than half the 4 MiB stream ring: written in chunks.
            await endpoint.publish_message(2, b"\x00" * 6_000_000)
            await endpoint.publish_message(1, b"small")
            await _wait_for(lambda: len(arrivals) == 2)
            # Unsubscribing resets the stream; a new subscription still gets frames.
            await client.unsubscribe("/CAM_FRONT/image_rect_compressed")
            await _wait_for(lambda: not endpoint.get_subscriptions_for_channel(2))
            await endpoint.publish_message(1, b"after")
            await _wait_for(lambda: len(arrivals) == 3)
        finally:
            await client.disconnect()
            await server.stop()
        return arrivals

    assert asyncio.run(run()) == ["/tf", "/CAM_FRONT/image_rect_compressed", "/tf"]


def test_listener_survives_handler_errors_and_stop_closes_sessions(tmp_path: Path) -> None:
    async def run() -> None:
        calls: list[str] = []
        started = asyncio.Event()

        async def handler(session: WebTransportSession) -> None:
            calls.append(session.path)
            if len(calls) == 1:
                raise RuntimeError("boom")
            started.set()
            await session.wait_closed()

        listener = WebTransportListener(handler, port=_free_udp_port())
        await listener.start()
        with pytest.raises(RuntimeError, match="already running"):
            await listener.start()
        url = f"https://127.0.0.1:{listener.port}/"
        certificate_file = _write_certificate(listener, tmp_path)
        failed = await connect_webtransport(url, certificate_file=certificate_file)
        with pytest.raises(WebTransportClosed):
            await asyncio.wait_for(failed.recv(), 5)
        session = await connect_webtransport(url, certificate_file=certificate_file)
        await asyncio.wait_for(started.wait(), 5)
        await listener.stop()
        with pytest.raises(WebTransportClosed):
            await asyncio.wait_for(session.recv(), 5)
        with pytest.raises(WebTransportClosed):
            await session.send("{}")
        await session.close()
        assert calls == ["/", "/"]

    asyncio.run(run())


def test_listener_start_fails_on_port_in_use() -> None:
    async def run() -> None:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.bind(("127.0.0.1", 0))
            listener = WebTransportListener(_close_at_once, port=int(sock.getsockname()[1]))
            with pytest.raises(OSError, match="in use"):
                await listener.start()

    asyncio.run(run())


def test_connect_webtransport_rejects_other_certificate(tmp_path: Path) -> None:
    async def run() -> None:
        listener = WebTransportListener(_close_at_once, port=_free_udp_port())
        await listener.start()
        other = tmp_path / "other.pem"
        other.write_bytes(create_self_signed_certificate().certificate_pem)
        try:
            with pytest.raises(WebTransportClosed, match="cannot connect"):
                await connect_webtransport(
                    f"https://127.0.0.1:{listener.port}/", certificate_file=other, timeout=2
                )
        finally:
            await listener.stop()

    asyncio.run(run())


def test_connect_webtransport_rejects_non_https_url() -> None:
    with pytest.raises(ValueError, match="https://"):
        asyncio.run(connect_webtransport("ws://127.0.0.1:1/"))


# ---- session edge cases, on a scripted QUIC session ----


class _FakeQuic:
    """Just enough of an aiopquic session to script a WebTransportSession."""

    stream_ring_cap = 1 << 20

    def __init__(self) -> None:
        self.events_queue: asyncio.Queue[QuicEvent] = asyncio.Queue()
        self.stream_queues: dict[int, asyncio.Queue[QuicEvent]] = {}
        self.sent: list[tuple[int, bytes]] = []
        self.ring_used: dict[int, int] = {}
        self.full_streams: set[int] = set()
        self.drain_events: dict[int, asyncio.Event] = {}
        self.on_arm: Callable[[int], None] = lambda _stream_id: None
        self.send_error: Exception | None = None
        self.create_error: Exception | None = None
        self.create_gate: asyncio.Event | None = None
        self.resets: list[int] = []
        self.closes = 0
        self.close_args: list[tuple[int, bytes]] = []
        self.cleared = 0

    async def events(self) -> AsyncIterator[QuicEvent]:
        while True:
            yield await self.events_queue.get()

    async def receive_stream_data(self, stream_id: int) -> AsyncIterator[QuicEvent]:
        queue = self.stream_queues.setdefault(stream_id, asyncio.Queue())
        while True:
            yield await queue.get()

    def push(self, stream_id: int, data: bytes, *, end_stream: bool = False) -> None:
        self.stream_queues.setdefault(stream_id, asyncio.Queue()).put_nowait(
            WebTransportStreamDataReceived(stream_id, memoryview(data), end_stream)
        )

    async def create_stream(self, *, bidir: bool) -> int:
        if self.create_gate is not None:
            await self.create_gate.wait()
        if self.create_error is not None:
            raise self.create_error
        return 0 if bidir else 3

    def send_stream_data(self, stream_id: int, data: bytes) -> None:
        if self.send_error is not None:
            raise self.send_error
        if stream_id in self.full_streams:
            self.full_streams.discard(stream_id)
            raise BufferError
        self.sent.append((stream_id, data))

    def set_stream_priority(self, stream_id: int, priority: int) -> int:
        del stream_id
        return priority

    def tx_data_ring_used(self, stream_id: int) -> int:
        return self.ring_used.get(stream_id, 0)

    def get_tx_data_drain_event(self, stream_id: int) -> asyncio.Event:
        return self.drain_events.setdefault(stream_id, asyncio.Event())

    def set_tx_data_drain_pending(self, stream_id: int) -> None:
        self.on_arm(stream_id)

    def clear_tx_data_drain_pending(self, stream_id: int) -> None:
        del stream_id
        self.cleared += 1

    def reset_stream(self, stream_id: int) -> None:
        self.resets.append(stream_id)

    def close(self, error_code: int = 0, reason: bytes = b"") -> None:
        self.close_args.append((error_code, reason))
        self.closes += 1
        self.events_queue.put_nowait(WebTransportSessionClosed())


def _scripted(
    quic: _FakeQuic, *, control_stream_id: int | None = 0, max_message_size: int | None = None
) -> WebTransportSession:
    return WebTransportSession(
        cast("QuicSession", quic),
        control_stream_id=control_stream_id,
        max_message_size=max_message_size,
    )


def test_session_client_takes_first_bidirectional_stream_as_control() -> None:
    async def run() -> list[str | bytes]:
        quic = _FakeQuic()
        session = _scripted(quic, control_stream_id=None)
        quic.events_queue.put_nowait(WebTransportNewStream(stream_id=1))
        quic.events_queue.put_nowait(WebTransportNewStream(stream_id=7))
        quic.push(1, encode_control_record("hello"))
        quic.push(7, encode_stream_record(b"frame"))
        await session.wait_ready()
        received = [await session.recv(), await session.recv()]
        await session.send("reply")
        assert quic.sent == [(1, encode_control_record("reply"))]
        quic.push(1, b"", end_stream=True)
        with pytest.raises(WebTransportClosed, match="control stream ended"):
            await session.recv()
        await session.close()
        return received

    assert sorted(asyncio.run(run()), key=str) == [b"frame", "hello"]


def test_session_closes_on_invalid_record_and_ignores_reset_streams() -> None:
    async def run() -> None:
        quic = _FakeQuic()
        session = _scripted(quic)
        quic.events_queue.put_nowait(WebTransportNewStream(stream_id=3))
        quic.stream_queues.setdefault(3, asyncio.Queue()).put_nowait(WebTransportStreamReset(3))
        quic.push(0, b"\x09\x00\x00\x00\x00")
        with pytest.raises(WebTransportClosed, match="invalid record"):
            await asyncio.wait_for(session.recv(), 5)
        assert quic.closes >= 1

    asyncio.run(run())


def test_session_send_on_stream_waits_for_backlog_and_retries_full_ring() -> None:
    async def run() -> None:
        quic = _FakeQuic()
        session = _scripted(quic)
        quic.full_streams.add(3)
        await session.send_on_stream(5, b"small")
        assert quic.sent == [(3, encode_stream_record(b"small"))]

        # A large frame returns only once its bytes have left the ring.
        quic.ring_used[3] = 20_000
        task = asyncio.ensure_future(session.send_on_stream(5, b"x" * 20_000))
        await asyncio.sleep(0.01)
        assert not task.done()
        quic.ring_used[3] = 0
        quic.drain_events[3].set()
        await task

        # The ring drains between arming and waiting.
        quic.ring_used[3] = 20_000

        def drain(stream_id: int) -> None:
            quic.ring_used[stream_id] = 0

        quic.on_arm = drain
        await session.send_on_stream(5, b"y" * 20_000)
        assert quic.cleared == 1
        await session.close()

    asyncio.run(run())


def test_session_release_stream_unblocks_its_sender() -> None:
    async def run() -> None:
        quic = _FakeQuic()
        session = _scripted(quic)
        quic.ring_used[3] = 20_000
        task = asyncio.ensure_future(session.send_on_stream(5, b"x" * 20_000))
        await asyncio.sleep(0.01)
        session.release_stream(5)
        session.release_stream(5)
        quic.ring_used[3] = 0
        await task
        assert quic.resets == [3]

        quic.ring_used[3] = 20_000
        blocked = asyncio.ensure_future(session.send_on_stream(6, b"x" * 20_000))
        await asyncio.sleep(0.01)
        await session.close()
        with pytest.raises(WebTransportClosed):
            await blocked
        session.release_stream(6)
        assert quic.resets == [3]
        with pytest.raises(WebTransportClosed):
            await session.send_on_stream(6, b"z")

    asyncio.run(run())


def test_session_reports_closed_connection_on_send() -> None:
    async def run() -> None:
        quic = _FakeQuic()
        session = _scripted(quic)
        quic.send_error = ConnectionError("gone")
        with pytest.raises(WebTransportClosed):
            await session.send("{}")

        quic = _FakeQuic()
        session = _scripted(quic)
        quic.create_error = ConnectionError("gone")
        with pytest.raises(WebTransportClosed):
            await session.send_on_stream(1, b"frame")
        assert session.is_closed
        await session.close()
        assert quic.closes == 1

    asyncio.run(run())


def test_listener_ignores_session_that_closes_before_its_control_stream() -> None:
    async def run() -> None:
        quic = _FakeQuic()
        quic.create_error = ConnectionError("gone")
        handled: list[WebTransportSession] = []

        async def handler(session: WebTransportSession) -> None:
            handled.append(session)

        listener = WebTransportListener(handler)
        await listener._accept(cast("QuicSession", quic))
        assert handled == []

    asyncio.run(run())


def test_session_closes_on_message_over_max_message_size() -> None:
    async def run() -> None:
        quic = _FakeQuic()
        session = _scripted(quic, max_message_size=4)
        quic.push(0, encode_control_record("ok"))
        assert await asyncio.wait_for(session.recv(), 5) == "ok"
        quic.push(0, encode_control_record("too long"))
        with pytest.raises(WebTransportClosed, match="invalid record"):
            await asyncio.wait_for(session.recv(), 5)

    asyncio.run(run())


def test_session_send_keeps_concurrent_control_records_whole() -> None:
    async def run() -> None:
        quic = _FakeQuic()
        quic.stream_ring_cap = 8
        session = _scripted(quic)
        quic.ring_used[0] = 100
        quic.full_streams.add(0)
        first = asyncio.ensure_future(session.send(b"a" * 12))
        await asyncio.sleep(0.01)
        second = asyncio.ensure_future(session.send(b"b" * 12))
        await asyncio.sleep(0.01)
        assert quic.sent == []
        quic.ring_used[0] = 0
        quic.drain_events[0].set()
        await asyncio.wait_for(asyncio.gather(first, second), 5)
        written = b"".join(data for stream_id, data in quic.sent if stream_id == 0)
        assert written == encode_control_record(b"a" * 12) + encode_control_record(b"b" * 12)
        await session.close()

    asyncio.run(run())


def test_session_release_stream_during_creation_discards_frame() -> None:
    async def run() -> None:
        quic = _FakeQuic()
        session = _scripted(quic)
        quic.create_gate = asyncio.Event()
        task = asyncio.ensure_future(session.send_on_stream(5, b"stale"))
        await asyncio.sleep(0.01)
        session.release_stream(5)
        quic.create_gate.set()
        await asyncio.wait_for(task, 5)
        assert quic.sent == []
        assert quic.resets == [3]

        await session.send_on_stream(5, b"fresh")
        assert quic.sent == [(3, encode_stream_record(b"fresh"))]
        await session.close()

    asyncio.run(run())


def test_session_closes_when_control_stream_is_reset() -> None:
    async def run() -> None:
        quic = _FakeQuic()
        session = _scripted(quic)
        quic.stream_queues.setdefault(0, asyncio.Queue()).put_nowait(WebTransportStreamReset(0))
        with pytest.raises(WebTransportClosed, match="control stream reset"):
            await asyncio.wait_for(session.recv(), 5)
        assert session.is_closed

    asyncio.run(run())


def test_session_release_stream_during_write_cancels_only_that_send() -> None:
    async def run() -> None:
        quic = _FakeQuic()
        session = _scripted(quic)
        quic.full_streams.add(3)
        quic.ring_used[3] = 1 << 20
        task = asyncio.ensure_future(session.send_on_stream(5, b"x" * 20_000))
        await asyncio.sleep(0.01)
        session.release_stream(5)
        quic.ring_used[3] = 0
        await asyncio.wait_for(task, 5)
        assert not session.is_closed
        assert quic.sent == []

        await session.send("still open")
        assert quic.sent[-1] == (0, encode_control_record("still open"))
        await session.close()

    asyncio.run(run())


def test_session_stops_reading_while_receive_budget_is_spent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("robo_ws_bridge.webtransport._RECEIVE_BUDGET_BYTES", 4)

    async def run() -> list[str | bytes]:
        quic = _FakeQuic()
        session = _scripted(quic)
        quic.events_queue.put_nowait(WebTransportNewStream(stream_id=3))
        quic.push(3, b"".join(encode_stream_record(frame) for frame in (b"aaaa", b"bbbb", b"cc")))
        await _wait_for(lambda: session._incoming_bytes == 4)
        await asyncio.sleep(0.01)
        assert session._incoming_bytes == 4
        received = [await asyncio.wait_for(session.recv(), 5) for _ in range(3)]
        await session.close()
        with pytest.raises(WebTransportClosed):
            await session.recv()
        return received

    assert asyncio.run(run()) == [b"aaaa", b"bbbb", b"cc"]


def test_client_forwards_max_message_size_to_webtransport(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, object]] = []

    async def fake_connect(url: str, **options: object) -> object:
        calls.append({"url": url, **options})
        return object()

    monkeypatch.setattr("robo_ws_bridge.webtransport.connect_webtransport", fake_connect)
    client = WebSocketBridgeClient("https://127.0.0.1:8766/", max_message_size=1_048_576)

    asyncio.run(client._attempt_connection())

    assert calls == [
        {"url": "https://127.0.0.1:8766/", "certificate_file": None, "max_message_size": 1_048_576}
    ]


def test_session_drops_records_waiting_for_budget_when_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("robo_ws_bridge.webtransport._RECEIVE_BUDGET_BYTES", 4)

    async def run() -> list[str | bytes]:
        quic = _FakeQuic()
        session = _scripted(quic)
        quic.events_queue.put_nowait(WebTransportNewStream(stream_id=3))
        quic.push(3, encode_stream_record(b"aaaa") + encode_stream_record(b"bbbb"))
        await _wait_for(lambda: session._incoming_bytes == 4)
        await session.close()
        received = [await session.recv()]
        with pytest.raises(WebTransportClosed):
            await session.recv()
        return received

    assert asyncio.run(run()) == [b"aaaa"]


def test_session_reports_peer_close_code() -> None:
    async def run() -> WebTransportClosed:
        quic = _FakeQuic()
        session = _scripted(quic)
        quic.events_queue.put_nowait(
            WebTransportSessionClosed(error_code=1008, reason=memoryview(b"rejected"))
        )
        with pytest.raises(WebTransportClosed) as closed:
            await asyncio.wait_for(session.recv(), 5)
        return closed.value

    closed = asyncio.run(run())
    assert closed.rcvd is not None
    assert (closed.rcvd.code, closed.rcvd.reason) == (1008, "rejected")


def test_session_close_sends_code_and_reason() -> None:
    async def run() -> list[tuple[int, bytes]]:
        quic = _FakeQuic()
        session = _scripted(quic)
        await session.close(1008, "policy")
        return quic.close_args

    assert asyncio.run(run())[0] == (1008, b"policy")


def test_session_release_stream_forgets_released_keys() -> None:
    async def run() -> int:
        quic = _FakeQuic()
        session = _scripted(quic)
        await session.send_on_stream(5, b"frame")
        for key in (5, 6, 7):
            session.release_stream(key)
        await session.close()
        return len(session._key_owners)

    assert asyncio.run(run()) == 0
