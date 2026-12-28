from __future__ import annotations

import asyncio
import json
import logging
import secrets
import struct
import time
import uuid
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable
from contextlib import suppress
from dataclasses import dataclass, field, replace
from typing import Literal, Protocol, cast, overload

from websockets.asyncio.server import Server, serve
from websockets.exceptions import ConnectionClosed, InvalidHandshake
from websockets.typing import Subprotocol

from .ws_types import (
    AdvertiseMessage,
    BinaryOpCodes,
    ChannelInfo,
    JsonMessage,
    JsonOpCodes,
    PlaybackCommand,
    PlaybackControlRequest,
    PlaybackState,
    RemoveStatusMessage,
    SerializedTimestamp,
    ServerCapabilities,
    ServerInfoMessage,
    StatusLevel,
    StatusMessage,
    SubscribeMessage,
    UnadvertiseMessage,
    UnsubscribeMessage,
)

JsonValue = str | int | float | bool | None | list["JsonValue"] | dict[str, "JsonValue"]
JsonDict = dict[str, JsonValue]

Logger = logging.getLogger(__name__)


class _InvalidHandshakeLogFilter(logging.Filter):
    """Rewrite websockets' handshake-failure tracebacks into one-line warnings.

    Non-WebSocket clients (HTTP/1.0 text browsers, health checks, port scanners)
    otherwise produce a full ERROR traceback for every connection attempt.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        if not record.exc_info:
            return True
        exception = record.exc_info[1]
        if not isinstance(exception, InvalidHandshake):
            return True
        reason = str(exception)
        if exception.__cause__ is not None:
            reason = f"{reason} ({exception.__cause__})"
        record.msg = "rejected invalid WebSocket handshake: %s"
        record.args = (reason,)
        record.exc_info = None
        record.exc_text = None
        record.levelno = logging.WARNING
        record.levelname = logging.getLevelName(logging.WARNING)
        return True


_INVALID_HANDSHAKE_LOG_FILTER = _InvalidHandshakeLogFilter()


def install_invalid_handshake_log_filter() -> None:
    """Log invalid client handshakes as one-line warnings instead of tracebacks."""
    logging.getLogger("websockets.server").addFilter(_INVALID_HANDSHAKE_LOG_FILTER)


DeliveryPolicy = Literal["reliable", "latest"]
OfferResult = Literal["queued", "replaced", "overflow"]

_OUTBOX_HARD_LIMIT_BYTES = 1 << 20
_TIME_OUTBOX_KEY = -1
_PLAYBACK_STATE_OUTBOX_KEY = -2
_CONTROL_OUTBOX_KEY = -3
_PLAYBACK_CONTROL_HEADER = struct.Struct("<BfBQI")
_PLAYBACK_STATE_HEADER = struct.Struct("<BBQfBI")
_MAX_TIMESTAMP_NS = ((1 << 32) - 1) * 1_000_000_000 + 999_999_999


class BridgeConnection(Protocol):
    """A client connection carrying Foxglove protocol messages.

    ``websockets`` server connections satisfy it, as do WebTransport sessions.
    Sends and iteration raise ``websockets.exceptions.ConnectionClosed`` once
    the connection is gone.
    """

    async def send(self, message: str | bytes) -> None: ...

    async def close(self, code: int = 1000, reason: str = "") -> None: ...

    def __aiter__(self) -> AsyncIterator[str | bytes]: ...

    @property
    def remote_address(self) -> object: ...


class StreamMultiplexedConnection(ABC):
    """Connection that carries each outbox key on an independent stream.

    The endpoint sends frames of different keys concurrently over such a
    connection, keeping at most one frame per key in flight, so a large or
    retransmitting frame delays only its own subscription.
    """

    @abstractmethod
    async def send(self, message: str | bytes) -> None:
        """Send a control message."""

    @abstractmethod
    async def send_on_stream(self, key: int, frame: bytes) -> None:
        """Send a binary frame on the stream owned by ``key``; return once it left."""

    @abstractmethod
    def release_stream(self, key: int) -> None:
        """Abort the stream owned by ``key`` and discard its unsent data."""


@dataclass(frozen=True, slots=True)
class Channel:
    """Description of a server channel.

    ``delivery`` controls how frames queue for slow clients: ``"reliable"``
    delivers every published frame in order, ``"latest"`` keeps only the
    newest pending frame per channel (older unsent frames are replaced).
    """

    id: int
    topic: str
    encoding: str
    schema_name: str
    schema: str
    schema_encoding: str | None = None
    delivery: DeliveryPolicy = "reliable"

    def as_channel_info(self) -> ChannelInfo:
        payload: ChannelInfo = {
            "id": self.id,
            "topic": self.topic,
            "encoding": self.encoding,
            "schemaName": self.schema_name,
            "schema": self.schema,
        }
        if self.schema_encoding is not None:
            payload["schemaEncoding"] = self.schema_encoding
        return payload


@dataclass(frozen=True, slots=True)
class OutboxFrame:
    """One queued frame and the subscription key that owns it."""

    key: int
    payload: bytes | str


class ConnectionOutbox:
    """Bounded per-connection send queue that never blocks publishers.

    Frames for ``"latest"`` channels replace any unsent frame with the same
    key, so a slow client always receives the newest data. ``"reliable"``
    frames keep FIFO order; once ``hard_limit_bytes`` of reliable frames are
    pending, overflow is reported so the endpoint can reset the slow connection.
    Pending ``latest`` frames, at most one per key, do not count toward it.
    """

    def __init__(self, *, hard_limit_bytes: int = _OUTBOX_HARD_LIMIT_BYTES) -> None:
        self._hard_limit_bytes = hard_limit_bytes
        self._reliable: deque[OutboxFrame] = deque()
        self._latest: dict[int, OutboxFrame] = {}
        self._in_flight: set[int] = set()
        self._has_frames = asyncio.Event()
        self._take_latest_next = False
        self._reliable_bytes = 0
        self.pending_bytes = 0
        self.dropped_frames = 0

    def offer(self, key: int, frame: bytes | str, *, delivery: DeliveryPolicy) -> OfferResult:
        """Queue one frame; replaces the pending frame for ``latest`` keys."""
        queued = OutboxFrame(key, frame)
        if delivery == "latest":
            previous = self._latest.get(key)
            if previous is not None:
                self.pending_bytes -= len(previous.payload)
                if key != _TIME_OUTBOX_KEY:
                    self.dropped_frames += 1
            self._latest[key] = queued
            result: OfferResult = "replaced" if previous is not None else "queued"
        else:
            if self._reliable_bytes + len(frame) > self._hard_limit_bytes:
                self.dropped_frames += 1
                return "overflow"
            self._reliable.append(queued)
            self._reliable_bytes += len(frame)
            result = "queued"
        self.pending_bytes += len(frame)
        self._has_frames.set()
        return result

    def discard(self, key: int) -> None:
        """Discard every pending frame owned by a subscription key."""
        removed = self._latest.pop(key, None)
        if removed is not None:
            self.pending_bytes -= len(removed.payload)
            self.dropped_frames += 1
        if not self._reliable:
            return
        remaining: deque[OutboxFrame] = deque()
        while self._reliable:
            frame = self._reliable.popleft()
            if frame.key == key:
                self.pending_bytes -= len(frame.payload)
                self._reliable_bytes -= len(frame.payload)
                self.dropped_frames += 1
            else:
                remaining.append(frame)
        self._reliable = remaining

    def clear(self) -> None:
        """Drop every queued frame; in-flight sends are unaffected.

        Used on a hard seek to discard stale pre-seek frames. These are not
        counted as congestion drops because the caller is deliberately
        replacing the stream, not losing data to a slow client.
        """
        self._reliable.clear()
        self._latest.clear()
        self._reliable_bytes = 0
        self.pending_bytes = 0

    def clear_data(self) -> None:
        """Drop queued data and time frames while preserving control messages."""
        self._latest = {key: frame for key, frame in self._latest.items() if key < _TIME_OUTBOX_KEY}
        self._reliable = deque(frame for frame in self._reliable if frame.key < 0)
        self._reliable_bytes = sum(len(frame.payload) for frame in self._reliable)
        self.pending_bytes = self._reliable_bytes + sum(
            len(frame.payload) for frame in self._latest.values()
        )

    def move_data_to(self, other: ConnectionOutbox) -> None:
        """Hand every queued subscription frame to ``other``, keeping control messages.

        A queued time frame is dropped: ``other`` gets its own copy of every time.
        """
        for frame in self._reliable:
            if frame.key >= 0:
                other._reliable.append(frame)
                other._reliable_bytes += len(frame.payload)
                other.pending_bytes += len(frame.payload)
        for key, frame in self._latest.items():
            if key >= 0:
                other._latest[key] = frame
                other.pending_bytes += len(frame.payload)
        other.dropped_frames += self.dropped_frames
        self.dropped_frames = 0
        self._reliable = deque(frame for frame in self._reliable if frame.key < 0)
        self._latest.clear()
        self._reliable_bytes = sum(len(frame.payload) for frame in self._reliable)
        self.pending_bytes = self._reliable_bytes
        other._has_frames.set()

    def is_key_busy(self, key: int) -> bool:
        """True while a subscription has an in-flight or pending frame."""
        return (
            key in self._in_flight
            or key in self._latest
            or any(frame.key == key for frame in self._reliable)
        )

    def complete(self, key: int) -> None:
        """Mark an in-flight frame as sent."""
        self._in_flight.discard(key)
        if self._reliable or self._latest:
            self._has_frames.set()

    async def next_frame(self, *, skip_busy_keys: bool = False) -> OutboxFrame:
        """Wait for and remove the next frame to send.

        With ``skip_busy_keys``, frames whose key already has a frame in flight
        stay queued, so several keys can be sent concurrently while each key
        keeps its order.
        """
        while True:
            frame = self._pop(skip_busy_keys=skip_busy_keys)
            if frame is not None:
                self._in_flight.add(frame.key)
                return frame
            self._has_frames.clear()
            await self._has_frames.wait()

    def _pop(self, *, skip_busy_keys: bool) -> OutboxFrame | None:
        busy = self._in_flight if skip_busy_keys else set()
        reliable_index = next(
            (index for index, frame in enumerate(self._reliable) if frame.key not in busy),
            None,
        )
        latest_key = next((key for key in self._latest if key not in busy), None)
        if reliable_index is None and latest_key is None:
            return None
        take_latest = latest_key is not None and (self._take_latest_next or reliable_index is None)
        self._take_latest_next = not self._take_latest_next
        if take_latest:
            assert latest_key is not None
            frame = self._latest.pop(latest_key)
        else:
            assert reliable_index is not None
            frame = self._reliable[reliable_index]
            del self._reliable[reliable_index]
            self._reliable_bytes -= len(frame.payload)
        self.pending_bytes -= len(frame.payload)
        return frame


@dataclass(slots=True)
class ConnectionState:
    """Mutable state for a connected client."""

    websocket: BridgeConnection
    subscriptions: dict[int, int] = field(default_factory=dict)
    outbox: ConnectionOutbox = field(default_factory=ConnectionOutbox)
    close_task: asyncio.Task[None] | None = None
    # In-flight sends of a stream-multiplexed connection, by outbox key.
    stream_sends: dict[int, asyncio.Task[None]] = field(default_factory=dict)
    # Lets the client move another connection's subscriptions to this one, once.
    move_token: str | None = None


JsonHandler = Callable[[ConnectionState, JsonDict], Awaitable[None] | None]
BinaryHandler = Callable[[ConnectionState, bytes], Awaitable[None] | None]
ConnectionHandler = Callable[[ConnectionState], Awaitable[None] | None]
SubscriptionHandler = Callable[[ConnectionState, int, int], Awaitable[None] | None]
PlaybackControlHandler = Callable[
    [PlaybackControlRequest], Awaitable[PlaybackState] | PlaybackState
]


def _ensure_awaitable(result: Awaitable[None] | None) -> Awaitable[None]:
    if result is None:
        return asyncio.sleep(0)
    return result


class WebSocketBridgeEndpoint:
    """Foxglove WebSocket protocol state independent of a TCP listener."""

    def __init__(
        self,
        *,
        name: str = "websocket-bridge",
        capabilities: Iterable[str] = (),
        metadata: dict[str, str] | None = None,
        supported_encodings: Iterable[str] | None = None,
        session_id: str | None = None,
        playback_time_range: tuple[int, int] | None = None,
    ) -> None:
        self._name = name
        self._capabilities = list(capabilities)
        self._metadata = dict(metadata or {})
        self._supported_encodings = list(supported_encodings or [])
        self._session_id = uuid.uuid4().hex if session_id is None else session_id
        self._playback_time_range = self._validate_playback_time_range(playback_time_range)
        playback_capability = ServerCapabilities.PLAYBACK_CONTROL.value
        if self._playback_time_range is not None:
            if playback_capability not in self._capabilities:
                self._capabilities.append(playback_capability)
        elif playback_capability in self._capabilities:
            raise ValueError("playbackControl requires playback_time_range")

        self._channels: dict[int, Channel] = {}
        self._connections: dict[BridgeConnection, ConnectionState] = {}
        self._json_handlers: dict[str, list[JsonHandler]] = {}
        self._binary_handlers: dict[int, list[BinaryHandler]] = {}

        self._on_connect: list[ConnectionHandler] = []
        self._on_disconnect: list[ConnectionHandler] = []
        self._on_subscribe: list[SubscriptionHandler] = []
        self._on_unsubscribe: list[SubscriptionHandler] = []
        self._playback_control_handler: PlaybackControlHandler | None = None
        self._playback_state: PlaybackState | None = None

        self._webtransport_metadata: dict[str, str] | None = None

        self._state_lock = asyncio.Lock()
        self._disconnected_dropped_frames = 0

    @staticmethod
    def _validate_playback_time_range(
        playback_time_range: tuple[int, int] | None,
    ) -> tuple[int, int] | None:
        if playback_time_range is None:
            return None
        start_time, end_time = playback_time_range
        if not 0 <= start_time <= end_time <= _MAX_TIMESTAMP_NS:
            raise ValueError(
                "playback_time_range must be ordered, non-negative, and representable as "
                "Foxglove timestamps"
            )
        return playback_time_range

    def announce_webtransport(self, port: int, certificate_sha256: str | None = None) -> None:
        """Offer WebSocket clients to move to WebTransport on ``port`` of the same host.

        The offer is in ``serverInfo``'s metadata, which clients that don't know it
        ignore. Only subscriptions move along, so per-connection state of your own
        handlers and playback control are not supported. ``certificate_sha256`` is
        the hash browsers need to accept a self-signed certificate.
        """
        if self._playback_time_range is not None:
            raise ValueError("playback control cannot move to WebTransport")
        self._webtransport_metadata = {"webtransport.port": str(port)}
        if certificate_sha256 is not None:
            self._webtransport_metadata["webtransport.sha256"] = certificate_sha256

    async def close_connections(self) -> None:
        """Close every client currently attached to this endpoint."""
        to_close = list(self._connections.values())
        for state in to_close:
            await state.websocket.close()

    def register_channel(self, channel: Channel) -> None:
        """Register or replace a channel that should be advertised to clients."""
        self._channels[channel.id] = channel

    async def advertise_channel(self, channel: Channel, *, update_registry: bool = True) -> None:
        """Advertise a single channel to all clients."""
        if update_registry:
            self.register_channel(channel)
        message: AdvertiseMessage = {
            "op": JsonOpCodes.ADVERTISE.value,
            "channels": [channel.as_channel_info()],
        }
        await self._broadcast_json(message)

    async def advertise_channels(
        self,
        channels: Iterable[Channel],
        *,
        update_registry: bool = True,
    ) -> None:
        """Advertise multiple channels to all clients."""
        channel_infos: list[ChannelInfo] = []
        for channel in channels:
            if update_registry:
                self.register_channel(channel)
            channel_infos.append(channel.as_channel_info())
        if not channel_infos:
            return
        message: AdvertiseMessage = {
            "op": JsonOpCodes.ADVERTISE.value,
            "channels": channel_infos,
        }
        await self._broadcast_json(message)

    def unregister_channel(self, channel_id: int) -> None:
        """Remove a previously advertised channel."""
        self._channels.pop(channel_id, None)

    def register_json_handler(self, opcode: JsonOpCodes | str, handler: JsonHandler) -> None:
        """Register a coroutine to process JSON messages for a specific opcode."""
        op_value = opcode.value if isinstance(opcode, JsonOpCodes) else opcode
        self._json_handlers.setdefault(op_value, []).append(handler)

    def register_binary_handler(self, opcode: BinaryOpCodes | int, handler: BinaryHandler) -> None:
        """Register a coroutine to process binary frames for a specific opcode."""
        op_value = int(opcode)
        self._binary_handlers.setdefault(op_value, []).append(handler)

    def on_connect(self, handler: ConnectionHandler) -> None:
        """Attach a handler that runs when a client connects."""
        self._on_connect.append(handler)

    def on_disconnect(self, handler: ConnectionHandler) -> None:
        """Attach a handler that runs when a client disconnects."""
        self._on_disconnect.append(handler)

    def on_subscribe(self, handler: SubscriptionHandler) -> None:
        """Attach a handler that runs when a client subscribes to a channel."""
        self._on_subscribe.append(handler)

    def on_unsubscribe(self, handler: SubscriptionHandler) -> None:
        """Attach a handler that runs when a client unsubscribes from a channel."""
        self._on_unsubscribe.append(handler)

    def on_playback_control(self, handler: PlaybackControlHandler) -> None:
        """Set the handler for play, pause, speed, and seek requests."""
        self._playback_control_handler = handler

    @property
    def connections(self) -> list[ConnectionState]:
        """Return a snapshot of the active connections."""
        return list(self._connections.values())

    def get_subscriptions_for_channel(self, channel_id: int) -> list[tuple[BridgeConnection, int]]:
        """Get all (websocket, subscription_id) pairs for a specific channel.

        This is useful for custom message routing in proxies and other advanced
        use cases where you need to know which clients are subscribed to a channel.

        Args:
            channel_id: The channel ID to query subscriptions for

        Returns:
            List of (websocket, subscription_id) tuples for all subscriptions to this channel
        """
        results: list[tuple[BridgeConnection, int]] = []
        for state in self._connections.values():
            for sub_id, subscribed_channel in state.subscriptions.items():
                if subscribed_channel == channel_id:
                    results.append((state.websocket, sub_id))
        return results

    async def advertise_all(self) -> None:
        """Broadcast current channel advertisement to every connected client."""
        if not self._channels:
            return
        message: AdvertiseMessage = {
            "op": JsonOpCodes.ADVERTISE.value,
            "channels": [channel.as_channel_info() for channel in self._channels.values()],
        }
        await self._broadcast_json(message)

    async def unadvertise(self, channel_ids: Iterable[int]) -> None:
        """Broadcast unadvertise to clients and end their subscriptions to the channels."""
        removed_ids = list(channel_ids)
        message: UnadvertiseMessage = {
            "op": JsonOpCodes.UNADVERTISE.value,
            "channelIds": removed_ids,
        }
        await self._broadcast_json(message)
        # Detach from every connection before the first handler runs: a client may
        # subscribe to a new channel with the same id while a handler is waiting.
        ended = [
            (
                state,
                self._detach_subscriptions(
                    state,
                    [
                        sub_id
                        for sub_id, channel_id in state.subscriptions.items()
                        if channel_id in removed_ids
                    ],
                ),
            )
            for state in self._connections.values()
        ]
        for state, detached in ended:
            await self._notify_unsubscribed(state, detached)

    async def publish_message(
        self,
        channel_id: int,
        payload: bytes,
        *,
        timestamp_ns: int | None = None,
    ) -> None:
        """Queue a binary message for all subscribers of a specific channel.

        Never blocks on slow clients: frames go through each connection's
        outbox and a per-connection sender task delivers them.
        """
        timestamp = timestamp_ns if timestamp_ns is not None else time.time_ns()
        frame_prefix = bytearray(1 + 4 + 8)
        frame_prefix[0] = int(BinaryOpCodes.MESSAGE_DATA)
        struct.pack_into("<Q", frame_prefix, 5, timestamp)
        channel = self._channels.get(channel_id)
        delivery: DeliveryPolicy = "reliable" if channel is None else channel.delivery

        for state in list(self._connections.values()):
            for subscription_id, subscribed_channel in state.subscriptions.items():
                if subscribed_channel != channel_id:
                    continue
                struct.pack_into("<I", frame_prefix, 1, subscription_id)
                result = state.outbox.offer(
                    subscription_id, bytes(frame_prefix) + payload, delivery=delivery
                )
                if result == "overflow" and state.close_task is None:
                    state.close_task = asyncio.create_task(
                        state.websocket.close(
                            code=1013,
                            reason="Reliable playback queue overflow",
                        )
                    )

    async def publish_time(self, timestamp_ns: int) -> None:
        """Broadcast the current server time to every connected client."""
        frame = struct.pack("<BQ", int(BinaryOpCodes.TIME), timestamp_ns)
        for state in list(self._connections.values()):
            state.outbox.offer(_TIME_OUTBOX_KEY, frame, delivery="latest")

    def broadcast_playback_state(self, playback_state: PlaybackState) -> None:
        """Queue a playback-state update for every connected client."""
        self._playback_state = replace(playback_state, request_id=None)
        for state in list(self._connections.values()):
            self._queue_playback_state(state, playback_state)

    def _queue_playback_state(
        self,
        state: ConnectionState,
        playback_state: PlaybackState,
    ) -> None:
        frame = self._encode_playback_state(playback_state)
        result = state.outbox.offer(
            _PLAYBACK_STATE_OUTBOX_KEY,
            frame,
            delivery="reliable",
        )
        if result == "overflow" and state.close_task is None:
            state.close_task = asyncio.create_task(
                state.websocket.close(
                    code=1013,
                    reason="Playback control queue overflow",
                )
            )

    def clear_pending_frames(self) -> None:
        """Drop every connection's queued frames, e.g. before a hard seek.

        Stale frames buffered for slow clients would otherwise arrive after the
        new stream restarts, making the client jump back to pre-seek data.
        """
        for state in self._connections.values():
            state.outbox.clear_data()

    def are_all_subscribers_busy(self, channel_id: int) -> bool:
        """True when every subscription for a channel already has queued work."""
        subscriptions = [
            (state, subscription_id)
            for state in self._connections.values()
            for subscription_id, subscribed_channel in state.subscriptions.items()
            if subscribed_channel == channel_id
        ]
        return bool(subscriptions) and all(
            state.outbox.is_key_busy(subscription_id) for state, subscription_id in subscriptions
        )

    @property
    def dropped_frames(self) -> int:
        """Frames dropped or replaced across current and closed connections."""
        return self._disconnected_dropped_frames + sum(
            state.outbox.dropped_frames for state in self._connections.values()
        )

    async def _run_sender(self, state: ConnectionState) -> None:
        if isinstance(state.websocket, StreamMultiplexedConnection):
            await self._run_multiplexed_sender(state, state.websocket)
        else:
            await self._run_serial_sender(state)

    async def _run_serial_sender(self, state: ConnectionState) -> None:
        try:
            while True:
                frame = await state.outbox.next_frame()
                try:
                    await state.websocket.send(frame.payload)
                finally:
                    state.outbox.complete(frame.key)
        except ConnectionClosed:
            Logger.debug("Client disconnected; stopping outbox sender")
        except (OSError, RuntimeError):
            Logger.exception("Outbox sender failed; closing client connection")
            await state.websocket.close(code=1011, reason="Playback sender failed")

    async def _run_multiplexed_sender(
        self, state: ConnectionState, connection: StreamMultiplexedConnection
    ) -> None:
        try:
            while True:
                frame = await state.outbox.next_frame(skip_busy_keys=True)
                task = asyncio.create_task(self._send_multiplexed(state, connection, frame))
                state.stream_sends[frame.key] = task
        finally:
            sends = list(state.stream_sends.values())
            for task in sends:
                task.cancel()
            await asyncio.gather(*sends, return_exceptions=True)

    async def _send_multiplexed(
        self, state: ConnectionState, connection: StreamMultiplexedConnection, frame: OutboxFrame
    ) -> None:
        try:
            if frame.key == _CONTROL_OUTBOX_KEY or isinstance(frame.payload, str):
                await connection.send(frame.payload)
            else:
                await connection.send_on_stream(frame.key, frame.payload)
        except ConnectionClosed:
            Logger.debug("Client disconnected; dropping multiplexed frame")
        except (OSError, RuntimeError):
            Logger.exception("Multiplexed send failed; closing client connection")
            await state.websocket.close(code=1011, reason="Playback sender failed")
        finally:
            # A discarded key's send was already completed, and the key may be reused.
            if state.stream_sends.get(frame.key) is asyncio.current_task():
                del state.stream_sends[frame.key]
                state.outbox.complete(frame.key)

    async def send_message_to_subscription(
        self,
        websocket: BridgeConnection,
        subscription_id: int,
        payload: bytes,
        *,
        timestamp_ns: int | None = None,
    ) -> None:
        """Send a binary message to a specific client subscription.

        This is useful for proxies and custom message routing logic where you need
        to send messages to specific clients rather than broadcasting to all
        subscribers of a channel.

        Args:
            websocket: The client websocket connection
            subscription_id: The subscription ID for this client
            payload: The message payload bytes
            timestamp_ns: Optional timestamp in nanoseconds (defaults to current time)
        """
        timestamp = timestamp_ns if timestamp_ns is not None else time.time_ns()
        frame_prefix = bytearray(1 + 4 + 8)
        frame_prefix[0] = int(BinaryOpCodes.MESSAGE_DATA)
        struct.pack_into("<I", frame_prefix, 1, subscription_id)
        struct.pack_into("<Q", frame_prefix, 5, timestamp)

        try:
            await websocket.send(bytes(frame_prefix) + payload)
        except ConnectionClosed:
            Logger.debug("Client disconnected while sending message")

    async def send_status(
        self,
        level: StatusLevel,
        message: str,
        *,
        status_id: str | None = None,
    ) -> None:
        """Broadcast a status JSON message to every client."""
        payload: StatusMessage = {
            "op": JsonOpCodes.STATUS.value,
            "level": int(level),
            "message": message,
        }
        if status_id is not None:
            payload["id"] = status_id
        await self._broadcast_json(payload)

    async def remove_status(self, status_ids: Iterable[str]) -> None:
        """Remove status messages from the Foxglove Problems panel by ID."""
        payload: RemoveStatusMessage = {
            "op": JsonOpCodes.REMOVE_STATUS.value,
            "statusIds": list(status_ids),
        }
        await self._broadcast_json(payload)

    async def clear_session(self, new_session_id: str | None = None) -> str:
        """Rotate the session ID and tell connected clients to clear cached state."""
        self._session_id = uuid.uuid4().hex if new_session_id is None else new_session_id
        for state in list(self._connections.values()):
            self._queue_json_frame(state, json.dumps(self._server_info(state)))
        return self._session_id

    def _queue_json_frame(self, state: ConnectionState, frame: str) -> None:
        """Queue a pre-serialized reliable JSON control frame for one connection."""
        result = state.outbox.offer(_CONTROL_OUTBOX_KEY, frame, delivery="reliable")
        if result == "overflow" and state.close_task is None:
            state.close_task = asyncio.create_task(
                state.websocket.close(
                    code=1013,
                    reason="Control queue overflow",
                )
            )

    async def _broadcast_json(self, message: JsonMessage) -> None:
        """Queue a reliable JSON control message for every connection."""
        frame = json.dumps(message)
        for state in list(self._connections.values()):
            self._queue_json_frame(state, frame)

    async def handle_connection(self, websocket: BridgeConnection) -> None:
        """Handle the lifetime of a single client connection."""
        state = ConnectionState(websocket=websocket)
        if self._webtransport_metadata is not None and isinstance(
            websocket, StreamMultiplexedConnection
        ):
            state.move_token = secrets.token_urlsafe()
        async with self._state_lock:
            self._connections[websocket] = state
        sender = asyncio.create_task(self._run_sender(state))
        try:
            await self._send_server_info(state)
            if self._channels:
                advertise_msg: AdvertiseMessage = {
                    "op": JsonOpCodes.ADVERTISE.value,
                    "channels": [channel.as_channel_info() for channel in self._channels.values()],
                }
                self._queue_json_frame(state, json.dumps(advertise_msg))
            if self._playback_state is not None:
                self._queue_playback_state(state, self._playback_state)
            for handler in self._on_connect:
                await _ensure_awaitable(handler(state))
            async for raw in websocket:
                if isinstance(raw, str):
                    await self._handle_json_frame(state, raw)
                else:
                    await self._handle_binary_frame(state, raw)
        except ConnectionClosed:
            Logger.debug("Client connection closed")
        finally:
            sender.cancel()
            with suppress(asyncio.CancelledError):
                await sender
            if state.close_task is not None:
                with suppress(asyncio.CancelledError, ConnectionClosed):
                    await state.close_task
            async with self._state_lock:
                self._connections.pop(websocket, None)
                self._disconnected_dropped_frames += state.outbox.dropped_frames
            for handler in self._on_disconnect:
                await _ensure_awaitable(handler(state))

    async def _send_server_info(self, state: ConnectionState) -> None:
        await state.websocket.send(json.dumps(self._server_info(state)))

    def _server_info(self, state: ConnectionState) -> ServerInfoMessage:
        message: ServerInfoMessage = {
            "op": JsonOpCodes.SERVER_INFO.value,
            "name": self._name,
            "capabilities": list(self._capabilities),
        }
        if self._supported_encodings:
            message["supportedEncodings"] = list(self._supported_encodings)
        metadata = dict(self._metadata)
        if state.move_token is not None:
            metadata["webtransport.token"] = state.move_token
        elif self._webtransport_metadata is not None and not isinstance(
            state.websocket, StreamMultiplexedConnection
        ):
            metadata.update(self._webtransport_metadata)
        if metadata:
            message["metadata"] = metadata
        message["sessionId"] = self._session_id
        if self._playback_time_range is not None:
            start_time, end_time = self._playback_time_range
            message["dataStartTime"] = self._serialize_timestamp(start_time)
            message["dataEndTime"] = self._serialize_timestamp(end_time)
        return message

    @staticmethod
    def _serialize_timestamp(timestamp_ns: int) -> SerializedTimestamp:
        return {
            "sec": timestamp_ns // 1_000_000_000,
            "nsec": timestamp_ns % 1_000_000_000,
        }

    async def _handle_json_frame(self, state: ConnectionState, payload: str) -> None:
        try:
            message = json.loads(payload)
        except json.JSONDecodeError:
            Logger.warning("Invalid JSON payload from client")
            return

        if not isinstance(message, dict) or "op" not in message:
            Logger.debug("Ignoring JSON payload without opcode")
            return

        op_value = str(message["op"])

        if op_value == JsonOpCodes.SUBSCRIBE.value:
            await self._apply_subscriptions(state, cast("SubscribeMessage", message))
        elif op_value == JsonOpCodes.UNSUBSCRIBE.value:
            await self._remove_subscriptions(state, cast("UnsubscribeMessage", message))
        elif op_value == JsonOpCodes.MOVE_CONNECTION.value:
            await self._move_connection(state, message.get("token"))

        handlers = self._json_handlers.get(op_value, [])
        for handler in handlers:
            await _ensure_awaitable(handler(state, message))

    async def _handle_binary_frame(self, state: ConnectionState, payload: bytes) -> None:
        if not payload:
            return
        opcode = payload[0]
        if opcode == int(BinaryOpCodes.PLAYBACK_CONTROL_REQUEST):
            await self._handle_playback_control_request(state, payload)
        handlers = self._binary_handlers.get(opcode, [])
        for handler in handlers:
            await _ensure_awaitable(handler(state, payload))

    async def _handle_playback_control_request(
        self,
        state: ConnectionState,
        payload: bytes,
    ) -> None:
        if self._playback_time_range is None:
            await self._send_error(state, "Server does not support playback control")
            return
        if self._playback_control_handler is None:
            await self._send_error(state, "Server has no playback control handler")
            return
        try:
            request = self._decode_playback_control_request(payload)
        except (UnicodeDecodeError, ValueError):
            Logger.warning("Invalid playback control request")
            await state.websocket.close(code=1002, reason="Invalid playback control request")
            return

        try:
            result = self._playback_control_handler(request)
            if isinstance(result, PlaybackState):
                playback_state = result
            else:
                playback_state = await result
        except ValueError as error:
            await self._send_error(state, str(error))
            return
        self.broadcast_playback_state(replace(playback_state, request_id=request.request_id))

    @staticmethod
    def _decode_playback_control_request(payload: bytes) -> PlaybackControlRequest:
        if len(payload) < 1 + _PLAYBACK_CONTROL_HEADER.size:
            raise ValueError("playback control request is too short")
        command_value, playback_speed, had_seek, seek_time, request_id_length = (
            _PLAYBACK_CONTROL_HEADER.unpack_from(payload, 1)
        )
        request_id_start = 1 + _PLAYBACK_CONTROL_HEADER.size
        request_id_end = request_id_start + request_id_length
        if len(payload) < request_id_end:
            raise ValueError("playback control request ID is truncated")
        try:
            playback_command = PlaybackCommand(command_value)
        except ValueError as error:
            raise ValueError("invalid playback command") from error
        request_id = payload[request_id_start:request_id_end].decode("utf-8")
        return PlaybackControlRequest(
            playback_command=playback_command,
            playback_speed=playback_speed,
            seek_time=seek_time if had_seek else None,
            request_id=request_id,
        )

    @staticmethod
    def _encode_playback_state(playback_state: PlaybackState) -> bytes:
        request_id = playback_state.request_id.encode("utf-8") if playback_state.request_id else b""
        try:
            header = _PLAYBACK_STATE_HEADER.pack(
                int(BinaryOpCodes.PLAYBACK_STATE),
                int(playback_state.status),
                playback_state.current_time,
                playback_state.playback_speed,
                playback_state.did_seek,
                len(request_id),
            )
        except struct.error as error:
            raise ValueError("playback state contains an out-of-range value") from error
        return header + request_id

    @staticmethod
    async def _send_error(state: ConnectionState, message: str) -> None:
        payload: StatusMessage = {
            "op": JsonOpCodes.STATUS.value,
            "level": 2,
            "message": message,
        }
        await state.websocket.send(json.dumps(payload))

    async def _apply_subscriptions(self, state: ConnectionState, message: SubscribeMessage) -> None:
        subscriptions = message["subscriptions"]
        for entry in subscriptions:
            sub_id = entry["id"]
            channel_id = entry["channelId"]
            if sub_id < 0:
                # Negative keys are reserved for the endpoint's own outbox traffic.
                await self._send_error(state, f"Invalid subscription id {sub_id}")
                continue
            previous_channel_id = state.subscriptions.get(sub_id)
            if previous_channel_id is not None:
                self._discard_subscription_frames(state, sub_id)
                for handler in self._on_unsubscribe:
                    await _ensure_awaitable(handler(state, sub_id, previous_channel_id))
            state.subscriptions[sub_id] = channel_id
            for handler in self._on_subscribe:
                await _ensure_awaitable(handler(state, sub_id, channel_id))

    async def _remove_subscriptions(
        self, state: ConnectionState, message: UnsubscribeMessage
    ) -> None:
        await self._notify_unsubscribed(
            state, self._detach_subscriptions(state, message["subscriptionIds"])
        )

    async def _move_connection(self, source: ConnectionState, token: JsonValue) -> None:
        """Continue ``source``'s subscriptions on the connection that was given ``token``.

        From one moment on every frame goes to the target instead, so the client
        misses none and gets none twice. ``connectionMoved`` marks that moment on
        the target, and on the source that nothing follows.
        """
        target = next(
            (
                state
                for state in self._connections.values()
                if state.move_token is not None and state.move_token == token
            ),
            None,
        )
        if (
            target is None
            or target.subscriptions
            or isinstance(source.websocket, StreamMultiplexedConnection)
        ):
            Logger.warning("Ignoring a request to move to an unknown or used connection")
            return
        target.move_token = None
        # The target's subscriptions start before the source's end, so handlers
        # that count subscribers never see none.
        started = dict(source.subscriptions)
        for sub_id, channel_id in started.items():
            for handler in self._on_subscribe:
                await _ensure_awaitable(handler(target, sub_id, channel_id))

        # While the handlers ran, channels may have ended or the target may be gone.
        is_target_open = target.websocket in self._connections
        moved = dict(source.subscriptions) if is_target_open else {}
        if is_target_open:
            source.subscriptions.clear()
            target.subscriptions.update(moved)
            self._connections.pop(source.websocket, None)
            message = json.dumps({"op": JsonOpCodes.CONNECTION_MOVED.value})
            # Before the moved frames, which may fill the queue up to its limit.
            self._queue_json_frame(target, message)
            source.outbox.move_data_to(target.outbox)
            self._queue_json_frame(source, message)
            Logger.info("Client moved to WebTransport: %s", target.websocket.remote_address)
        await self._notify_unsubscribed(
            target, {key: value for key, value in started.items() if key not in moved}
        )
        await self._notify_unsubscribed(source, moved)

    def _detach_subscriptions(
        self, state: ConnectionState, subscription_ids: Iterable[int]
    ) -> dict[int, int]:
        """Remove subscriptions and return the channel id of each one that existed."""
        detached: dict[int, int] = {}
        for sub_id in subscription_ids:
            channel_id = state.subscriptions.pop(sub_id, None)
            if channel_id is None:
                continue
            self._discard_subscription_frames(state, sub_id)
            detached[sub_id] = channel_id
        return detached

    async def _notify_unsubscribed(self, state: ConnectionState, detached: dict[int, int]) -> None:
        # Handlers get detached records: a client may reuse an id while one is running.
        for sub_id, channel_id in detached.items():
            for handler in self._on_unsubscribe:
                await _ensure_awaitable(handler(state, sub_id, channel_id))

    @staticmethod
    def _discard_subscription_frames(state: ConnectionState, subscription_id: int) -> None:
        state.outbox.discard(subscription_id)
        send = state.stream_sends.pop(subscription_id, None)
        if send is not None:
            # The frame may not have reached the transport yet; it must not
            # reach a later subscription that reuses this id.
            send.cancel()
            state.outbox.complete(subscription_id)
        if isinstance(state.websocket, StreamMultiplexedConnection):
            state.websocket.release_stream(subscription_id)

    @overload
    def get_connection(self, websocket: BridgeConnection) -> ConnectionState | None: ...

    @overload
    def get_connection(self, websocket: None = ...) -> list[ConnectionState]: ...

    def get_connection(
        self,
        websocket: BridgeConnection | None = None,
    ) -> ConnectionState | list[ConnectionState] | None:
        """Retrieve connection state for a specific websocket or all connections."""
        if websocket is None:
            return self.connections
        return self._connections.get(websocket)


class WebSocketBridgeServer(WebSocketBridgeEndpoint):
    """Foxglove protocol endpoint with its own WebSocket TCP listener."""

    def __init__(
        self,
        *,
        host: str = "127.0.0.1",
        port: int = 8765,
        name: str = "websocket-bridge",
        subprotocol: str | None = None,
        capabilities: Iterable[str] = (),
        metadata: dict[str, str] | None = None,
        supported_encodings: Iterable[str] | None = None,
        session_id: str | None = None,
        playback_time_range: tuple[int, int] | None = None,
        max_message_size: int | None = None,
    ) -> None:
        super().__init__(
            name=name,
            capabilities=capabilities,
            metadata=metadata,
            supported_encodings=supported_encodings,
            session_id=session_id,
            playback_time_range=playback_time_range,
        )
        self._host = host
        self._port = port
        self._subprotocols = (
            (subprotocol,)
            if subprotocol is not None
            else ("foxglove.sdk.v1", "foxglove.websocket.v1")
        )
        self._max_message_size = max_message_size
        self._server: Server | None = None

    async def start(self) -> None:
        """Start listening for client connections."""
        if self._server is not None:
            raise RuntimeError("server already running")

        Logger.info("Starting WebSocket bridge server on %s:%d", self._host, self._port)
        install_invalid_handshake_log_filter()
        self._server = await serve(
            self.handle_connection,
            self._host,
            self._port,
            subprotocols=[Subprotocol(value) for value in self._subprotocols],
            max_size=self._max_message_size,
        )

    async def stop(self) -> None:
        """Stop accepting new connections and close existing ones."""
        if self._server is None:
            return

        Logger.info("Stopping WebSocket bridge server")
        await self.close_connections()
        self._server.close()
        await self._server.wait_closed()
        self._server = None
