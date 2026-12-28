# robo-ws-bridge

A Python library implementing the Foxglove WebSocket protocol for streaming robotics data.

## Installation

```bash
uv add robo-ws-bridge
```

## Features

- **WebSocketBridgeServer**: Async server for publishing robotics data over WebSocket
- **WebSocketBridgeClient**: Async client for subscribing to data streams
- Native channel streaming, time synchronization, playback control, subscriptions, and status messages
- Extensible handlers for parameters, services, client publishing, connection graphs, and assets
- Optional WebTransport (HTTP/3) transport with the same messages, for weak and lossy links

## Usage

### Server Example

```python
import asyncio
from robo_ws_bridge.server import Channel
from robo_ws_bridge import WebSocketBridgeServer

async def main():
    server = WebSocketBridgeServer(host="0.0.0.0", port=8765, name="my-server")

    # Define and advertise a channel
    channel = Channel(
        id=1,
        topic="/sensor/data",
        encoding="json",
        schema_name="SensorData",
        schema='{"type": "object"}',
    )

    await server.start()
    await server.advertise_channel(channel)

    # Publish messages
    while True:
        data = b'{"temperature": 22.5}'
        await server.publish_message(channel.id, data)
        await asyncio.sleep(0.1)

asyncio.run(main())
```

### Playback control

Playback control uses our native async server implementation; it does not depend on the Foxglove SDK.
Supplying the recording time range advertises the `playbackControl` capability; the server accepts
the `foxglove.sdk.v1` subprotocol by default.

```python
from robo_ws_bridge import (
    PlaybackCommand,
    PlaybackControlRequest,
    PlaybackState,
    PlaybackStatus,
    WebSocketBridgeServer,
)

server = WebSocketBridgeServer(playback_time_range=(start_time_ns, end_time_ns))

async def control(request: PlaybackControlRequest) -> PlaybackState:
    if request.seek_time is not None:
        await recording.seek(request.seek_time)
    await recording.set_speed(request.playback_speed)
    if request.playback_command is PlaybackCommand.PLAY:
        await recording.play()
    else:
        await recording.pause()
    return PlaybackState(
        status=PlaybackStatus.PLAYING if recording.is_playing else PlaybackStatus.PAUSED,
        current_time=recording.current_time,
        playback_speed=recording.speed,
        did_seek=request.seek_time is not None,
    )

server.on_playback_control(control)
```

Each server endpoint has a unique session ID so reconnecting Foxglove clients
discard stale visualization state. Rotate it explicitly when switching runs:

```python
await server.clear_session()
```

Status IDs provide the same small lifecycle for the Problems panel:

```python
from robo_ws_bridge import StatusLevel

await server.send_status(StatusLevel.ERROR, "Playback failed", status_id="playback")
await server.remove_status(["playback"])
```

### Client Example

```python
import asyncio
from robo_ws_bridge import WebSocketBridgeClient

async def main():
    client = WebSocketBridgeClient("ws://localhost:8765")

    async def handle_message(channel, timestamp, data):
        print(f"{channel['topic']}: {data}")

    async def handle_advertise(channel):
        await client.subscribe(channel["topic"])

    client.on_message(handle_message)
    client.on_advertised_channel(handle_advertise)

    await client.connect()

    # Keep running until interrupted
    try:
        while True:
            await asyncio.sleep(1)
    finally:
        await client.disconnect()

asyncio.run(main())
```

### WebTransport

The `webtransport` extra serves the same Foxglove protocol over WebTransport
(HTTP/3 over QUIC). Each subscription gets its own QUIC stream, so a lost packet or a
large camera frame delays only that subscription. Frames up to 16 KiB always go
first, and large frames share the remaining bandwidth. On a weak link, high-rate topics such as `/tf` keep flowing while images slow down,
instead of the whole connection stalling behind a TCP queue.

```bash
uv add 'robo-ws-bridge[webtransport]'
```

QUIC runs in [picoquic](https://github.com/private-octopus/picoquic), through
[aiopquic](https://github.com/gmarzot/aiopquic), on its own thread with BBR
congestion control, which keeps lossy links usable. aiopquic has wheels for
Python 3.12+ on Linux (x86_64, aarch64, glibc 2.34+) and macOS 15+ arm64. On older
Python versions and other architectures the extra installs nothing; on older glibc or
macOS it can fail to install. The base `robo-ws-bridge` package always works for
WebSocket-only use. Sessions are served at the path `/`.

```python
from robo_ws_bridge import WebSocketBridgeServer
from robo_ws_bridge.webtransport import WebTransportBridgeServer

server = WebSocketBridgeServer(host="0.0.0.0", port=8765)
webtransport = WebTransportBridgeServer(server, host="0.0.0.0", port=8766)
await server.start()
await webtransport.start()
print(webtransport.certificate.sha256)  # pin this in clients
```

Both servers share one endpoint, so channels advertised and messages published once
reach WebSocket and WebTransport clients alike. Without a `certificate`, the
listener creates a 13-day self-signed ECDSA certificate, which browsers accept via
`serverCertificateHashes`. `load_or_create_self_signed_certificate(directory)`
stores one and reuses it until fewer than 3 days remain, so clients can keep
pinning the same hash across restarts. Pass `load_certificate(certfile, keyfile)`
to use your own.

`WebSocketBridgeClient` connects over WebTransport when given an `https://` URL.
`certificate_file` is a PEM certificate the server must present, such as its
self-signed one; without it the system roots are trusted:

```python
client = WebSocketBridgeClient("https://robot.local:8766/", certificate_file="server.pem")
```

#### Moving WebSocket clients to WebTransport

`announce_webtransport` tells WebSocket clients where the WebTransport listener is, so
people need only the `ws://` URL. [Digitalis](https://digitalis.marko.im/) then moves
over by itself where it can and stays on WebSocket otherwise. Other clients ignore the
offer. Call it before `server.start()`:

```python
await webtransport.start()
server.announce_webtransport(webtransport.port, webtransport.certificate.sha256)
await server.start()
```

Subscriptions move along. Servers with playback control, or with handlers that keep
other state per connection, should not announce it.

How a client moves:

1. `serverInfo.metadata` on the WebSocket has `webtransport.port` and, for a self-signed
   certificate, `webtransport.sha256`. The host is the one the client already uses.
2. The client opens the WebTransport session. Its `serverInfo` has the same `sessionId`
   and a `webtransport.token` in the metadata.
3. The client sends `{"op": "moveConnection", "token": "..."}` on the WebSocket, and
   nothing more there.
4. The server moves the subscriptions, with their ids, and sends `{"op": "connectionMoved"}`
   on both connections. On WebTransport, JSON messages before it repeat what the
   WebSocket got. On the WebSocket, it is the last message.
5. The client holds back WebTransport messages until that last message, then closes the
   WebSocket. No message is lost, repeated, or out of order.

#### Wire format

Messages are byte-for-byte the Foxglove WebSocket protocol messages; only the
framing differs (all integers little-endian):

- The server opens one bidirectional **control stream** after the session is
  accepted. Both directions carry records `[u8 kind][u32 length][payload]`, where
  kind `1` is a text (JSON) message and `2` is a binary message. Client requests
  such as `subscribe` go here.
- The server opens one **unidirectional stream per subscription** (and one for
  each other ordered message class, such as time or playback state). Each frame is
  `[u32 length][binary message]`. Unsubscribing resets the stream. Clients must
  accept and read every incoming unidirectional stream.

Browser example:

```javascript
const hash = Uint8Array.from(sha256Hex.match(/../g), (h) => parseInt(h, 16));
const wt = new WebTransport("https://robot.local:8766/", {
  serverCertificateHashes: [{ algorithm: "sha-256", value: hash }],
});
await wt.ready;
const { value: control } = await wt.incomingBidirectionalStreams.getReader().read();
// Read control records from control.readable, write subscribe records to
// control.writable, and read every stream from wt.incomingUnidirectionalStreams.
```

## Protocol Reference

See the [Foxglove WebSocket Protocol](https://docs.foxglove.dev/docs/connecting-to-data/frameworks/ws-protocol/) for protocol details.
