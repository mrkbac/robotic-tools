"""Foxglove bridge protocol over WebTransport (HTTP/3, QUIC).

The Foxglove messages are byte-for-byte the WebSocket protocol's; only their
framing differs. A WebTransport session carries:

* one server-opened bidirectional *control stream* carrying every JSON message
  and every binary message not routed to a subscription stream, in both
  directions, as records ``[u8 kind][u32 LE length][payload]`` where ``kind``
  is ``1`` for text (JSON) and ``2`` for binary;
* one server-opened unidirectional stream per subscription (and per server
  stream key such as time or playback state), carrying binary Foxglove frames
  as records ``[u32 LE length][frame]``.

Each subscription therefore has its own QUIC stream: a lost packet or a large
image only delays its own subscription. The endpoint keeps at most one frame
per subscription queued, and frames larger than 16 KiB are sent at a lower
priority than smaller ones, so a weak link delivers fewer images instead of
stalling every topic.

QUIC runs in picoquic (through aiopquic) on its own thread, with BBR congestion
control, which keeps lossy links usable where loss-based controllers collapse.
Requires Python 3.12 or newer and the ``webtransport`` extra.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import struct
import tempfile
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

from aiopquic.asyncio.webtransport import (
    WebTransportSession as QuicSession,
)
from aiopquic.asyncio.webtransport import (
    connect_webtransport as quic_connect,
)
from aiopquic.asyncio.webtransport import (
    serve_webtransport,
)
from aiopquic.quic.configuration import QuicConfiguration
from aiopquic.quic.events import (
    WebTransportNewStream,
    WebTransportSessionClosed,
    WebTransportStreamDataReceived,
)
from websockets.exceptions import ConnectionClosed
from websockets.frames import Close

from ._webtransport_certificate import (
    WebTransportCertificate,
    certificate_server_name,
    create_self_signed_certificate,
    load_certificate,
    load_or_create_self_signed_certificate,
)
from .server import StreamMultiplexedConnection

if TYPE_CHECKING:
    from _typeshed import StrPath
    from aiopquic.asyncio.webtransport import WebTransportServer

    from .server import WebSocketBridgeEndpoint

Logger = logging.getLogger(__name__)

CONTROL_TEXT = 1
CONTROL_BINARY = 2
_CONTROL_HEADER = struct.Struct("<BI")
_STREAM_HEADER = struct.Struct("<I")
_MAX_RECORD_BYTES = 256 * 1024 * 1024
# Frames up to this size are small: sent ahead of larger ones, without waiting.
_SMALL_RECORD_BYTES = 16 * 1024
# Received records wait for the consumer up to this many bytes; stream readers
# then stop reading, so QUIC flow control slows the sender.
_RECEIVE_BUDGET_BYTES = 8 * 1024 * 1024
# picoquic serves the lowest value first; equal even values share round-robin.
_PRIORITY_CONTROL = 0
_PRIORITY_SMALL = 2
_PRIORITY_BULK = 200
WEBTRANSPORT_PATH = "/"


class WebTransportClosed(ConnectionClosed):
    """The WebTransport session ended.

    Subclasses ``websockets.exceptions.ConnectionClosed`` so code written
    against the WebSocket transport handles both transports alike: a close
    code the peer sent is in :attr:`rcvd`.
    """

    def __init__(self, reason: str, *, code: int | None = None) -> None:
        super().__init__(None if code is None else Close(code, reason), None)
        self.close_reason = reason

    def __str__(self) -> str:
        return f"WebTransport session closed: {self.close_reason}"


def encode_control_record(message: str | bytes) -> bytes:
    """Frame one control-stream message."""
    if isinstance(message, str):
        payload = message.encode()
        kind = CONTROL_TEXT
    else:
        payload = message
        kind = CONTROL_BINARY
    return _CONTROL_HEADER.pack(kind, len(payload)) + payload


def encode_stream_record(frame: bytes) -> bytes:
    """Frame one binary message for a subscription stream."""
    return _STREAM_HEADER.pack(len(frame)) + frame


class RecordReader:
    """Reassemble length-prefixed records from stream chunks.

    Records longer than ``max_record_bytes`` (default 256 MiB) are rejected.
    """

    def __init__(self, *, is_control: bool, max_record_bytes: int | None = None) -> None:
        self._is_control = is_control
        self._max_record_bytes = _MAX_RECORD_BYTES if max_record_bytes is None else max_record_bytes
        self._header = _CONTROL_HEADER if is_control else _STREAM_HEADER
        self._buffer = bytearray()

    def feed(self, data: bytes | memoryview) -> list[str | bytes]:
        """Append stream data and return every record it completed."""
        self._buffer += data
        records: list[str | bytes] = []
        header_size = self._header.size
        while len(self._buffer) >= header_size:
            if self._is_control:
                kind, length = _CONTROL_HEADER.unpack_from(self._buffer)
            else:
                kind = CONTROL_BINARY
                (length,) = _STREAM_HEADER.unpack_from(self._buffer)
            if kind not in {CONTROL_TEXT, CONTROL_BINARY}:
                raise ValueError(f"unknown WebTransport control record kind {kind}")
            if length > self._max_record_bytes:
                raise ValueError(f"WebTransport record of {length} bytes exceeds the limit")
            end = header_size + length
            if len(self._buffer) < end:
                break
            payload = bytes(self._buffer[header_size:end])
            del self._buffer[:end]
            records.append(payload.decode() if kind == CONTROL_TEXT else payload)
        return records


class WebTransportSession(StreamMultiplexedConnection):
    """One WebTransport session speaking the Foxglove bridge protocol.

    Usable as a server connection by :meth:`WebSocketBridgeEndpoint.handle_connection`
    and as the client transport of :class:`~robo_ws_bridge.WebSocketBridgeClient`.
    Server sessions come from :class:`WebTransportListener`, client sessions
    from :func:`connect_webtransport`.
    """

    def __init__(
        self,
        quic: QuicSession,
        *,
        control_stream_id: int | None,
        release: Callable[[], Awaitable[None]] | None = None,
        max_message_size: int | None = None,
    ) -> None:
        self._quic = quic
        self._release = release
        self._max_message_size = max_message_size
        self.path = WEBTRANSPORT_PATH
        self._incoming: deque[str | bytes] = deque()
        self._incoming_bytes = 0
        self._has_incoming = asyncio.Event()
        self._has_receive_budget = asyncio.Event()
        self._has_receive_budget.set()
        self._key_streams: dict[int, int] = {}
        self._key_owners: dict[int, object] = {}
        self._priorities: dict[int, int] = {}
        self._control_stream_id = control_stream_id
        self._control_ready = asyncio.Event()
        self._control_lock = asyncio.Lock()
        self._closed_reason: str | None = None
        self._closed_code: int | None = None
        self._closed = asyncio.Event()
        self._tasks: set[asyncio.Task[None]] = set()
        self._released: asyncio.Task[None] | None = None
        if control_stream_id is not None:
            quic.set_stream_priority(control_stream_id, _PRIORITY_CONTROL)
            self._control_ready.set()
            self._start(self._read_stream(control_stream_id))
        self._start(self._read_events())

    @property
    def remote_address(self) -> tuple[str, int] | None:
        return self._quic.peer_address()

    @property
    def is_closed(self) -> bool:
        return self._closed_reason is not None

    async def wait_closed(self) -> None:
        await self._closed.wait()

    async def wait_ready(self) -> None:
        """Wait until the control stream can carry messages."""
        await self._control_ready.wait()
        self._raise_if_closed()

    def __aiter__(self) -> AsyncIterator[str | bytes]:
        return self._iterate()

    async def _iterate(self) -> AsyncIterator[str | bytes]:
        while True:
            yield await self.recv()

    async def recv(self) -> str | bytes:
        """Receive the next Foxglove message from any stream.

        Raises WebTransportClosed once the session ended and every message
        received before that was returned.
        """
        while not self._incoming:
            if self._closed_reason is not None:
                raise WebTransportClosed(self._closed_reason, code=self._closed_code)
            self._has_incoming.clear()
            await self._has_incoming.wait()
        record = self._incoming.popleft()
        self._incoming_bytes -= len(record)
        if self._incoming_bytes < _RECEIVE_BUDGET_BYTES:
            self._has_receive_budget.set()
        return record

    async def _deliver(self, record: str | bytes) -> None:
        """Queue a received record, waiting while the receive budget is spent."""
        while (
            self._incoming
            and self._incoming_bytes >= _RECEIVE_BUDGET_BYTES
            and self._closed_reason is None
        ):
            self._has_receive_budget.clear()
            await self._has_receive_budget.wait()
        if self._closed_reason is not None:
            return
        self._incoming.append(record)
        self._incoming_bytes += len(record)
        self._has_incoming.set()

    async def send(self, message: str | bytes) -> None:
        """Send one Foxglove message on the control stream."""
        await self.wait_ready()
        stream_id = self._control_stream_id
        assert stream_id is not None
        async with self._control_lock:
            await self._write(stream_id, encode_control_record(message))

    async def send_on_stream(self, key: int, frame: bytes) -> None:
        """Send a binary frame on the stream owned by ``key``.

        Small frames return at once while at most 16 KiB of the stream wait to
        be sent. Large frames return once sent, so a caller that waits keeps at
        most one per key queued, and they only use bandwidth that small frames
        leave unused.
        """
        self._raise_if_closed()
        owner = self._key_owners.setdefault(key, object())

        def is_released() -> bool:
            return self._key_owners.get(key) is not owner

        stream_id = self._key_streams.get(key)
        if stream_id is None:
            try:
                stream_id = await self._quic.create_stream(bidir=False)
            except ConnectionError as error:
                self.mark_closed("session closed")
                raise WebTransportClosed("session closed") from error
            if is_released():
                # release_stream(key) ran while the stream was being created.
                self._quic.reset_stream(stream_id)
                return
            self._key_streams[key] = stream_id
        record = encode_stream_record(frame)
        is_small = len(record) <= _SMALL_RECORD_BYTES
        priority = _PRIORITY_SMALL if is_small else _PRIORITY_BULK
        if self._priorities.get(stream_id) != priority:
            self._quic.set_stream_priority(stream_id, priority)
            self._priorities[stream_id] = priority
        await self._write(stream_id, record, is_cancelled=is_released)
        if is_released():
            return
        queued_limit = _SMALL_RECORD_BYTES if is_small else 0
        await self._wait_until(
            stream_id, lambda: self._quic.tx_data_ring_used(stream_id) <= queued_limit
        )

    def release_stream(self, key: int) -> None:
        """Abort the stream owned by ``key``, discarding its unsent data."""
        self._key_owners.pop(key, None)
        stream_id = self._key_streams.pop(key, None)
        if stream_id is None or self.is_closed:
            return
        self._priorities.pop(stream_id, None)
        self._quic.reset_stream(stream_id)
        self._quic.get_tx_data_drain_event(stream_id).set()

    async def close(self, code: int = 1000, reason: str = "") -> None:
        """Close the session and release its QUIC resources."""
        if not self.is_closed:
            self._quic.close(code, reason.encode())
            self.mark_closed(reason or "closed locally")
        assert self._released is not None
        await self._released

    def mark_closed(self, reason: str, *, code: int | None = None) -> None:
        """Record that the session ended and release every waiter."""
        if self._closed_reason is not None:
            return
        self._closed_reason = reason
        self._closed_code = code
        self._has_incoming.set()
        self._has_receive_budget.set()
        self._control_ready.set()
        for stream_id in self._key_streams.values():
            self._quic.get_tx_data_drain_event(stream_id).set()
        if self._control_stream_id is not None:
            self._quic.get_tx_data_drain_event(self._control_stream_id).set()
        self._closed.set()
        self._released = asyncio.ensure_future(self._release_quic())

    async def _release_quic(self) -> None:
        self._quic.close()
        if self._release is not None:
            await self._release()

    def _start(self, coroutine: Awaitable[None]) -> None:
        task = asyncio.ensure_future(coroutine)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _read_events(self) -> None:
        async for event in self._quic.events():
            if isinstance(event, WebTransportNewStream):
                stream_id = event.stream_id
                if self._control_stream_id is None and stream_id & 0x2 == 0:
                    self._control_stream_id = stream_id
                    self._control_ready.set()
                self._start(self._read_stream(stream_id))
            elif isinstance(event, WebTransportSessionClosed):
                if event.error_code:
                    reason = bytes(event.reason).decode(errors="replace")
                    self.mark_closed(reason or "session closed", code=event.error_code)
                break
        self.mark_closed("session closed")

    async def _read_stream(self, stream_id: int) -> None:
        is_control = stream_id == self._control_stream_id
        reader = RecordReader(is_control=is_control, max_record_bytes=self._max_message_size)
        async for event in self._quic.receive_stream_data(stream_id):
            if not isinstance(event, WebTransportStreamDataReceived):
                if is_control:
                    self.mark_closed("control stream reset")
                return
            try:
                records = reader.feed(event.data)
            except (ValueError, UnicodeDecodeError) as error:
                Logger.warning("Invalid WebTransport record: %s", error)
                await self.close(1002, "invalid record")
                return
            for record in records:
                await self._deliver(record)
            if event.end_stream and is_control:
                self.mark_closed("control stream ended")

    async def _write(
        self, stream_id: int, data: bytes, *, is_cancelled: Callable[[], bool] | None = None
    ) -> None:
        """Send ``data`` on a stream, waiting for ring space.

        Returns early, without closing the session, once ``is_cancelled``
        reports that the stream was reset on purpose.
        """
        capacity = self._quic.stream_ring_cap // 2
        view = memoryview(data)
        while view:
            chunk = view[:capacity]
            self._raise_if_closed()
            try:
                self._quic.send_stream_data(stream_id, bytes(chunk))
            except BufferError:
                await self._wait_until(
                    stream_id,
                    lambda: self._quic.tx_data_ring_used(stream_id) <= capacity,
                )
                if is_cancelled is not None and is_cancelled():
                    return
                continue
            except ConnectionError as error:
                self.mark_closed("session closed")
                raise WebTransportClosed("session closed") from error
            view = view[len(chunk) :]

    async def _wait_until(self, stream_id: int, is_done: Callable[[], bool]) -> None:
        event = self._quic.get_tx_data_drain_event(stream_id)
        while not is_done():
            self._raise_if_closed()
            event.clear()
            self._quic.set_tx_data_drain_pending(stream_id)
            if is_done():
                self._quic.clear_tx_data_drain_pending(stream_id)
                return
            await event.wait()
        self._raise_if_closed()

    def _raise_if_closed(self) -> None:
        if self._closed_reason is not None:
            raise WebTransportClosed(self._closed_reason, code=self._closed_code)


SessionHandler = Callable[[WebTransportSession], Awaitable[None]]


class WebTransportListener:
    """UDP listener accepting WebTransport sessions at ``https://host:port/``.

    ``handler`` runs for each session's lifetime; the session closes when it
    returns. Without ``certificate`` a fresh self-signed certificate is
    created; browsers pin it by :attr:`WebTransportCertificate.sha256`.
    ``max_message_size`` closes sessions that send a larger message.
    """

    def __init__(
        self,
        handler: SessionHandler,
        *,
        host: str = "127.0.0.1",
        port: int = 8765,
        certificate: WebTransportCertificate | None = None,
        max_message_size: int | None = None,
    ) -> None:
        self._handler = handler
        self._max_message_size = max_message_size
        self.host = host
        self.port = port
        self.certificate = certificate or create_self_signed_certificate(_certificate_names(host))
        self._server: WebTransportServer | None = None
        self._sessions: set[WebTransportSession] = set()

    async def start(self) -> None:
        """Start listening for WebTransport sessions.

        Raises OSError when the UDP port cannot be bound.
        """
        if self._server is not None:
            raise RuntimeError("WebTransport listener already running")
        # picoquic reads the certificate from files, once, at start.
        with tempfile.TemporaryDirectory(prefix="robo-ws-bridge-") as directory:
            certfile = Path(directory) / "cert.pem"
            keyfile = Path(directory) / "key.pem"
            certfile.write_bytes(self.certificate.certificate_pem)
            keyfile.touch(mode=0o600)
            keyfile.write_bytes(self.certificate.private_key_pem)
            self._server = await serve_webtransport(
                self.host,
                self.port,
                WEBTRANSPORT_PATH,
                handler=self._accept,
                cert_file=str(certfile),
                key_file=str(keyfile),
                configuration=QuicConfiguration(is_client=False),
            )
        Logger.info(
            "WebTransport listening on https://%s:%d/ (certificate sha256 %s)",
            self.host,
            self.port,
            self.certificate.sha256,
        )

    async def _accept(self, quic: QuicSession) -> None:
        try:
            control_stream_id = await quic.create_stream(bidir=True)
        except ConnectionError:
            return
        session = WebTransportSession(
            quic, control_stream_id=control_stream_id, max_message_size=self._max_message_size
        )
        self._sessions.add(session)
        try:
            await self._handler(session)
        except Exception:  # noqa: BLE001 - one failing session must not stop the listener
            Logger.exception("WebTransport session handler failed")
        finally:
            self._sessions.discard(session)
            await session.close()

    async def stop(self) -> None:
        """Close every session and stop listening."""
        for session in list(self._sessions):
            await session.close(1001, "server stopping")
        if self._server is not None:
            await self._server.aclose()
            self._server = None


class WebTransportBridgeServer(WebTransportListener):
    """WebTransport listener serving a :class:`WebSocketBridgeEndpoint`.

    Share the endpoint with a :class:`~robo_ws_bridge.WebSocketBridgeServer` to
    expose the same channels over both transports.
    """

    def __init__(
        self,
        endpoint: WebSocketBridgeEndpoint,
        *,
        host: str = "127.0.0.1",
        port: int = 8765,
        certificate: WebTransportCertificate | None = None,
        max_message_size: int | None = None,
    ) -> None:
        super().__init__(
            endpoint.handle_connection,
            host=host,
            port=port,
            certificate=certificate,
            max_message_size=max_message_size,
        )
        self.endpoint = endpoint


async def connect_webtransport(
    url: str,
    *,
    certificate_file: StrPath | None = None,
    timeout: float = 10.0,
    max_message_size: int | None = None,
) -> WebTransportSession:
    """Open a Foxglove bridge session to ``https://host:port/``.

    ``certificate_file`` is a PEM certificate to trust instead of the system
    roots, such as a server's self-signed certificate; the server must present
    exactly it. ``max_message_size`` closes the session when the server sends a
    larger message. Raises WebTransportClosed when the server cannot be reached or
    refuses the session.
    """
    parts = urlsplit(url)
    if parts.scheme != "https" or parts.hostname is None:
        raise ValueError(f"WebTransport URLs look like https://host:port/, got {url!r}")
    server_name = None
    ca_file = None
    if certificate_file is not None:
        ca_file = str(certificate_file)
        certificate_pem = await asyncio.to_thread(Path(certificate_file).read_bytes)
        server_name = certificate_server_name(certificate_pem)
    stack = contextlib.AsyncExitStack()
    try:
        quic = await stack.enter_async_context(
            quic_connect(
                parts.hostname,
                parts.port or 443,
                parts.path or WEBTRANSPORT_PATH,
                sni=server_name,
                ca_file=ca_file,
                timeout=timeout,
                configuration=QuicConfiguration(is_client=True),
            )
        )
    except (ConnectionError, TimeoutError) as error:
        await stack.aclose()
        raise WebTransportClosed(f"cannot connect to {url}: {error}") from error
    return WebTransportSession(
        quic, control_stream_id=None, release=stack.aclose, max_message_size=max_message_size
    )


def _certificate_names(host: str) -> list[str]:
    names = ["localhost", "127.0.0.1", "::1"]
    if host not in {"0.0.0.0", "::", ""} and host not in names:  # noqa: S104
        names.insert(0, host)
    return names


__all__ = [
    "RecordReader",
    "SessionHandler",
    "WebTransportBridgeServer",
    "WebTransportCertificate",
    "WebTransportClosed",
    "WebTransportListener",
    "WebTransportSession",
    "connect_webtransport",
    "create_self_signed_certificate",
    "encode_control_record",
    "encode_stream_record",
    "load_certificate",
    "load_or_create_self_signed_certificate",
]
