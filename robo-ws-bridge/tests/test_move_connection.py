"""Moving a WebSocket client's subscriptions to its WebTransport connection."""

from __future__ import annotations

import asyncio
import json
import logging
import struct
from typing import TYPE_CHECKING

import pytest
from robo_ws_bridge import WebSocketBridgeEndpoint
from robo_ws_bridge.server import (
    Channel,
    ConnectionState,
    DeliveryPolicy,
    StreamMultiplexedConnection,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Coroutine

_MOVED = {"op": "connectionMoved"}


class _Socket:
    """A WebSocket whose sends wait while ``can_send`` is cleared."""

    remote_address = ("192.0.2.10", 4242)

    def __init__(self) -> None:
        self.sent: list[str | bytes] = []
        self.can_send = asyncio.Event()
        self.can_send.set()
        self._incoming: asyncio.Queue[str | None] = asyncio.Queue()

    async def send(self, message: str | bytes) -> None:
        await self.can_send.wait()
        self.sent.append(message)

    async def close(self, code: int = 1000, reason: str = "") -> None:
        del code, reason
        self._incoming.put_nowait(None)

    async def __aiter__(self) -> AsyncIterator[str]:
        while (message := await self._incoming.get()) is not None:
            yield message

    def receive(self, message: dict[str, object]) -> None:
        self._incoming.put_nowait(json.dumps(message))

    @property
    def texts(self) -> list[dict[str, object]]:
        return [json.loads(message) for message in self.sent if isinstance(message, str)]

    @property
    def metadata(self) -> object:
        return self.texts[0].get("metadata")


class _Session(_Socket, StreamMultiplexedConnection):
    async def send_on_stream(self, key: int, frame: bytes) -> None:
        del key
        await self.send(frame)

    def release_stream(self, key: int) -> None:
        del key


async def _settle() -> None:
    for _ in range(50):
        await asyncio.sleep(0)


def _frame(subscription_id: int, timestamp: int, payload: bytes = b"data") -> bytes:
    return struct.pack("<BIQ", 1, subscription_id, timestamp) + payload


class _Lab:
    """An endpoint with a subscribed WebSocket client and its WebTransport session."""

    def __init__(self, *, delivery: DeliveryPolicy = "reliable") -> None:
        self.endpoint = WebSocketBridgeEndpoint(metadata={"proxy": "true"})
        self.endpoint.announce_webtransport(8766, "ab" * 32)
        self.endpoint.register_channel(Channel(1, "/tf", "cdr", "tf", "", delivery=delivery))
        self.events: list[tuple[str, str, int, int]] = []
        self.endpoint.on_subscribe(self._record("subscribe"))
        self.endpoint.on_unsubscribe(self._record("unsubscribe"))
        self.socket = _Socket()
        self.session = _Session()
        self.tasks = [
            asyncio.create_task(self.endpoint.handle_connection(self.socket)),
            asyncio.create_task(self.endpoint.handle_connection(self.session)),
        ]

    def _record(self, event: str) -> Callable[[ConnectionState, int, int], None]:
        def handler(state: ConnectionState, subscription_id: int, channel_id: int) -> None:
            name = "session" if state.websocket is self.session else "socket"
            self.events.append((event, name, subscription_id, channel_id))

        return handler

    @property
    def token(self) -> object:
        metadata = self.session.metadata
        assert isinstance(metadata, dict)
        return metadata["webtransport.token"]

    async def subscribe(self) -> None:
        await _settle()
        self.socket.receive({"op": "subscribe", "subscriptions": [{"id": 7, "channelId": 1}]})
        await _settle()

    async def move(self) -> None:
        self.socket.receive({"op": "moveConnection", "token": self.token})
        await _settle()

    async def close(self) -> None:
        await self.socket.close()
        await self.session.close()
        await asyncio.gather(*self.tasks)


def _run(scenario: Callable[[], Coroutine[None, None, None]]) -> None:
    asyncio.run(asyncio.wait_for(scenario(), 10))


def test_announce_webtransport_tells_websocket_clients_only() -> None:
    async def scenario() -> None:
        lab = _Lab()
        await _settle()
        assert lab.socket.metadata == {
            "proxy": "true",
            "webtransport.port": "8766",
            "webtransport.sha256": "ab" * 32,
        }
        assert lab.session.metadata == {"proxy": "true", "webtransport.token": lab.token}
        await lab.close()

    _run(scenario)


def test_announce_webtransport_omits_hash_of_a_trusted_certificate() -> None:
    async def scenario() -> None:
        endpoint = WebSocketBridgeEndpoint()
        endpoint.announce_webtransport(8766)
        socket = _Socket()
        task = asyncio.create_task(endpoint.handle_connection(socket))
        await _settle()
        assert socket.metadata == {"webtransport.port": "8766"}
        await socket.close()
        await task

    _run(scenario)


def test_announce_webtransport_rejects_playback_control() -> None:
    endpoint = WebSocketBridgeEndpoint(playback_time_range=(0, 1))
    with pytest.raises(ValueError, match="playback control"):
        endpoint.announce_webtransport(8766)


@pytest.mark.parametrize("delivery", ["reliable", "latest"])
def test_move_connection_neither_loses_nor_repeats_frames(delivery: DeliveryPolicy) -> None:
    async def scenario() -> None:
        lab = _Lab(delivery=delivery)
        await lab.subscribe()
        lab.socket.can_send.clear()
        await lab.endpoint.publish_message(1, b"data", timestamp_ns=1)  # on its way
        await _settle()
        await lab.endpoint.publish_message(1, b"data", timestamp_ns=2)  # still queued
        await lab.endpoint.publish_time(2)
        assert lab.endpoint.connections[0].outbox.pending_bytes > 0

        await lab.move()
        await lab.endpoint.publish_message(1, b"data", timestamp_ns=3)
        await _settle()
        lab.socket.can_send.set()
        await _settle()

        socket_frames = [message for message in lab.socket.sent if isinstance(message, bytes)]
        assert socket_frames == [_frame(7, 1)]
        assert lab.socket.texts[-1] == _MOVED
        assert lab.socket.sent[-1] == json.dumps(_MOVED)
        session_frames = [
            message
            for message in lab.session.sent
            if isinstance(message, bytes) and message[0] == 1
        ]
        assert session_frames == [_frame(7, 2), _frame(7, 3)]
        assert lab.session.texts[-1] == _MOVED
        assert lab.events == [
            ("subscribe", "socket", 7, 1),
            ("subscribe", "session", 7, 1),
            ("unsubscribe", "socket", 7, 1),
        ]
        assert [state.websocket for state in lab.endpoint.connections] == [lab.session]
        await lab.close()
        assert lab.endpoint.connections == []

    _run(scenario)


def test_move_connection_keeps_queued_control_messages_in_order() -> None:
    async def scenario() -> None:
        lab = _Lab()
        await lab.subscribe()
        lab.socket.can_send.clear()
        await lab.endpoint.publish_message(1, b"data", timestamp_ns=1)
        await _settle()
        await lab.endpoint.advertise_channel(Channel(2, "/odom", "cdr", "odom", ""))
        await lab.move()
        await lab.endpoint.unadvertise([2])
        lab.socket.can_send.set()
        await _settle()

        assert [text["op"] for text in lab.socket.texts[-2:]] == ["advertise", "connectionMoved"]
        assert [text["op"] for text in lab.session.texts[-3:]] == [
            "advertise",
            "connectionMoved",
            "unadvertise",
        ]
        await lab.close()

    _run(scenario)


def test_move_connection_moves_a_nearly_full_queue() -> None:
    async def scenario() -> None:
        lab = _Lab()
        await lab.subscribe()
        lab.session.can_send.clear()
        for channel_id in (2, 3):  # the first is on its way, the second waits
            schema = "x" * 300_000
            await lab.endpoint.advertise_channel(Channel(channel_id, "/odom", "cdr", "", schema))
        await _settle()
        lab.socket.can_send.clear()
        payload = b"x" * 160_000
        for timestamp in range(6):
            await lab.endpoint.publish_message(1, payload, timestamp_ns=timestamp)
            await _settle()
        await lab.move()
        assert [state.close_task for state in lab.endpoint.connections] == [None]
        lab.socket.can_send.set()
        lab.session.can_send.set()
        await _settle()

        frames = [
            message
            for connection in (lab.socket, lab.session)
            for message in connection.sent
            if isinstance(message, bytes)
        ]
        assert frames == [_frame(7, timestamp, payload) for timestamp in range(6)]
        await lab.close()

    _run(scenario)


def test_move_connection_drops_subscriptions_that_ended_meanwhile() -> None:
    async def scenario() -> None:
        lab = _Lab()

        async def end_channel(state: ConnectionState, _sub_id: int, _channel_id: int) -> None:
            if state.websocket is lab.session:
                await lab.endpoint.unadvertise([1])

        lab.endpoint.on_subscribe(end_channel)
        await lab.subscribe()
        await lab.move()

        assert lab.endpoint.get_subscriptions_for_channel(1) == []
        assert lab.events[-2:] == [
            ("unsubscribe", "socket", 7, 1),
            ("unsubscribe", "session", 7, 1),
        ]
        await lab.close()

    _run(scenario)


def test_move_connection_stays_when_the_target_closes_meanwhile() -> None:
    async def scenario() -> None:
        lab = _Lab()

        async def close_session(state: ConnectionState, _sub_id: int, _channel_id: int) -> None:
            if state.websocket is lab.session:
                await lab.session.close()
                await lab.tasks[1]

        lab.endpoint.on_subscribe(close_session)
        await lab.subscribe()
        await lab.move()

        assert lab.endpoint.get_subscriptions_for_channel(1) == [(lab.socket, 7)]
        assert _MOVED not in lab.socket.texts
        assert lab.events[-1] == ("unsubscribe", "session", 7, 1)
        await lab.close()

    _run(scenario)


@pytest.mark.parametrize("token", ["wrong", None, 5])
def test_move_connection_ignores_an_unknown_token(
    token: object, caplog: pytest.LogCaptureFixture
) -> None:
    async def scenario() -> None:
        lab = _Lab()
        await lab.subscribe()
        with caplog.at_level(logging.WARNING):
            lab.socket.receive({"op": "moveConnection", "token": token})
            await _settle()
        assert "Ignoring a request to move" in caplog.text
        assert lab.endpoint.get_subscriptions_for_channel(1) == [(lab.socket, 7)]
        await lab.close()

    _run(scenario)


def test_move_connection_accepts_a_token_once() -> None:
    async def scenario() -> None:
        lab = _Lab()
        await lab.subscribe()
        await lab.move()
        other = _Socket()
        task = asyncio.create_task(lab.endpoint.handle_connection(other))
        await _settle()
        other.receive({"op": "moveConnection", "token": lab.token})
        await _settle()
        assert _MOVED not in other.texts
        assert lab.endpoint.get_subscriptions_for_channel(1) == [(lab.session, 7)]
        await other.close()
        await task
        await lab.close()

    _run(scenario)


def test_clear_session_keeps_each_connections_metadata() -> None:
    async def scenario() -> None:
        lab = _Lab()
        await _settle()
        await lab.endpoint.clear_session("next")
        await _settle()
        for connection in (lab.socket, lab.session):
            assert connection.texts[-1]["sessionId"] == "next"
            assert connection.texts[-1]["metadata"] == connection.metadata
        await lab.close()

    _run(scenario)
