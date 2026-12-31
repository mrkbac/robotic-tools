"""Shared infrastructure for the `bridge` subcommands.

Connection helpers, dataclasses, status bookkeeping, and the JSON wire-format
converter are factored out so that the per-command modules in this package
stay focused on their own UX concerns.
"""

import asyncio
import logging
import socket
import struct
import sys
from collections.abc import Callable, Iterable
from contextlib import suppress
from dataclasses import dataclass
from enum import Enum
from ipaddress import IPv4Network, IPv6Network, ip_address
from urllib.parse import quote, urlencode, urlsplit

from rich.console import Console
from robo_ws_bridge import ConnectionGraph, WebSocketBridgeClient
from robo_ws_bridge.ws_types import ChannelInfo, ServerCapabilities, ServerInfoMessage, ServiceInfo
from small_mcap import DecoderFactoryProtocol, Schema

from pymcap_cli.cmd.bridge._schema_text import channel_to_schema_data, channel_to_schema_encoding

logger = logging.getLogger(__name__)
console = Console()

_DEFAULT_PORT = 8765
_DIGITALIS_URL = "https://digitalis.marko.im/"

_SIOCGIFADDR = 0x8915
_CONTAINER_INTERFACE_PREFIXES = ("docker", "br-", "veth", "virbr", "cni", "flannel")
_TAILSCALE_NETWORKS = (IPv4Network("100.64.0.0/10"), IPv6Network("fd7a:115c:a1e0::/48"))

_STATUS_LEVEL_LABELS = {0: "INFO", 1: "WARNING", 2: "ERROR"}
_STATUS_LEVEL_STYLES = {0: "cyan", 1: "yellow", 2: "red"}


class SortChoice(str, Enum):
    """Sort field choices for the channel display."""

    TOPIC = "topic"
    ID = "id"
    SCHEMA = "schema"


def channel_to_schema(channel: ChannelInfo) -> Schema:
    """Build a decoder-compatible MCAP `Schema` from a bridge channel advertisement."""
    return Schema(
        id=channel["id"],
        name=channel.get("schemaName", ""),
        encoding=channel_to_schema_encoding(channel),
        data=channel_to_schema_data(channel),
    )


class ChannelDecoderCache:
    """Per-channel message decoder lookup with negative caching.

    A factory that raises on a malformed schema (mcap_ros2_support_fast parses
    ros2msg eagerly) counts as "no decoder" for that channel and is not retried.
    """

    def __init__(self, factories: Iterable[DecoderFactoryProtocol]) -> None:
        self._factories = tuple(factories)
        self._decoders: dict[int, Callable[[bytes | memoryview], object] | None] = {}
        self._schemas: dict[int, Schema] = {}

    def decoder_for(self, channel: ChannelInfo) -> Callable[[bytes | memoryview], object] | None:
        channel_id = channel["id"]
        if channel_id in self._decoders:
            return self._decoders[channel_id]
        schema = channel_to_schema(channel)
        decoder: Callable[[bytes | memoryview], object] | None = None
        for factory in self._factories:
            try:
                decoder = factory.decoder_for(channel["encoding"], schema)
            except Exception:
                logger.exception(
                    f"Decoder construction failed for {channel['topic']} "
                    f"(schema={schema.name!r}, encoding={channel['encoding']!r})"
                )
                decoder = None
            if decoder is not None:
                break
        self._decoders[channel_id] = decoder
        if decoder is not None:
            self._schemas[channel_id] = schema
        return decoder

    def schema_for(self, channel_id: int) -> Schema | None:
        """Schema for a channel that resolved a decoder, else None."""
        return self._schemas.get(channel_id)


class ChannelSubscriptionManager:
    """Subscribe to matching bridge advertisements once per channel id."""

    def __init__(
        self,
        client: WebSocketBridgeClient,
        should_subscribe: Callable[[ChannelInfo], bool],
    ) -> None:
        self._client = client
        self._should_subscribe = should_subscribe
        self._subscribed_channel_ids: set[int] = set()
        self._next_subscription_id = 1

    def install(self) -> None:
        self._client.on_disconnect(self._clear_subscriptions)
        self._client.on_advertised_channel(self.subscribe_if_matching)
        self._client.on_channel_unadvertised(self._forget_channel)

    async def subscribe_existing(self) -> None:
        for channel in list(self._client.channels.values()):
            await self.subscribe_if_matching(channel)

    async def subscribe_if_matching(self, channel: ChannelInfo) -> None:
        channel_id = channel["id"]
        if channel_id in self._subscribed_channel_ids or not self._should_subscribe(channel):
            return

        subscription_id = self._next_subscription_id
        self._next_subscription_id += 1
        await self._client.subscribe_to_channel(subscription_id, channel_id)
        self._subscribed_channel_ids.add(channel_id)

    def _forget_channel(self, channel: ChannelInfo) -> None:
        self._subscribed_channel_ids.discard(channel["id"])

    def _clear_subscriptions(self) -> None:
        self._subscribed_channel_ids.clear()


@dataclass(frozen=True)
class BridgeStatus:
    """Status currently advertised by a bridge."""

    level: int
    message: str
    status_id: str | None = None


@dataclass(frozen=True)
class BridgeInfo:
    """Static introspection result for a Foxglove WebSocket bridge."""

    url: str
    server_info: ServerInfoMessage
    channels: tuple[ChannelInfo, ...]
    services: tuple[ServiceInfo, ...] = ()
    statuses: tuple[BridgeStatus, ...] = ()
    connection_graph: ConnectionGraph | None = None


class BridgeFetchError(RuntimeError):
    """Raised when the bridge cannot be reached or fails to advertise its server info."""


def to_ws_url(arg: str, default_port: int = _DEFAULT_PORT) -> str:
    """Normalize a bridge target into a ``ws://host:port`` URL.

    Anything not starting with ``ws://`` / ``wss://`` is treated as a host
    (or ``host:port``); the default port is appended when none is given.
    """
    if arg.startswith(("ws://", "wss://")):
        return arg

    try:
        host_ip = ip_address(arg)
    except ValueError:
        pass
    else:
        host = f"[{arg}]" if host_ip.version == 6 else arg
        return f"ws://{host}:{default_port}"

    parsed = urlsplit(f"//{arg}")
    try:
        has_port = parsed.port is not None
    except ValueError:
        has_port = True
    if has_port:
        return f"ws://{arg}"
    return f"ws://{parsed.netloc}:{default_port}"


def _binds_all_interfaces(host: str) -> bool:
    return host in {"", "0.0.0.0", "::"}  # noqa: S104


def _url_host(host: str) -> str:
    client_host = "127.0.0.1" if host in {"0.0.0.0", "::"} else host  # noqa: S104
    if ":" in client_host and not client_host.startswith("["):
        return f"[{client_host}]"
    return client_host


def _probe_route(family: socket.AddressFamily, target: tuple[str, int]) -> str | None:
    """Primary source address for reaching ``target`` (no packets are sent)."""
    with suppress(OSError), socket.socket(family, socket.SOCK_DGRAM) as probe:
        probe.connect(target)
        address = probe.getsockname()[0]
        if isinstance(address, str):
            return address
    return None


def _interface_ip_addresses() -> dict[str, str]:
    """IPv4 address of each network interface by name (Linux only)."""
    if sys.platform != "linux":
        return {}
    import fcntl  # noqa: PLC0415

    addresses: dict[str, str] = {}
    with suppress(OSError), socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        for _, name in socket.if_nameindex():
            # Fails for an interface without an IPv4 address.
            with suppress(OSError):
                request = struct.pack("256s", name.encode())
                reply = fcntl.ioctl(probe.fileno(), _SIOCGIFADDR, request)
                addresses[name] = socket.inet_ntoa(reply[20:24])
    return addresses


def _lan_ip_addresses() -> list[str]:
    """Best-effort routable IPv4 addresses, loopback and container bridges aside.

    Dependency-free: reads every interface on Linux, probes the default IPv4
    route and the Tailscale/CGNAT range (100.64.0.0/10, reached via Tailscale's
    100.100.100.100), then resolves the hostname. Elsewhere, interfaces on none
    of those may be missed: pass their address to ``--host`` explicitly.
    """
    interfaces = _interface_ip_addresses()
    addresses = set(interfaces.values())
    # Targets are never sent to; connect() only selects the source interface.
    for target in (("192.0.2.0", 9), ("100.100.100.100", 9)):
        address = _probe_route(socket.AF_INET, target)
        if address is not None:
            addresses.add(address)
    with suppress(OSError):
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            address = info[4][0]
            if isinstance(address, str):
                addresses.add(address)
    # The hostname may resolve to the bridges too.
    bridges = {
        ip for name, ip in interfaces.items() if name.startswith(_CONTAINER_INTERFACE_PREFIXES)
    }
    return sorted(ip for ip in addresses - bridges if not ip.startswith("127."))


def _lan_ipv6_hosts() -> list[str]:
    """Bracketed IPv6 source addresses of the default and Tailscale routes."""
    targets = (("2001:db8::", 9), ("fd7a:115c:a1e0::53", 9))
    addresses = {_probe_route(socket.AF_INET6, target) for target in targets}
    return sorted(f"[{ip}]" for ip in addresses if ip is not None and ip != "::1")


def display_hosts(host: str) -> list[str]:
    """Client-reachable hostnames to advertise for a bound ``--host``."""
    if not _binds_all_interfaces(host):
        return [_url_host(host)]
    if host == "::":
        # asyncio binds :: for IPv6 only.
        return ["[::1]", *_lan_ipv6_hosts()]
    return ["localhost", *_lan_ip_addresses()]


def describe_host(host: str) -> str:
    """Which network a displayed host is reached over."""
    if host == "localhost":
        return "This machine"
    try:
        address = ip_address(host.strip("[]"))
    except ValueError:
        return "Network"
    if address.is_loopback:
        return "This machine"
    return "Tailscale" if any(address in net for net in _TAILSCALE_NETWORKS) else "Network"


def create_digitalis_url(params: dict[str, str]) -> str:
    """Link that opens a source in the Digitalis web app, with each value fully escaped."""
    return f"{_DIGITALIS_URL}?{urlencode(params, quote_via=quote, safe='')}"


def _append_status(
    statuses: list[BridgeStatus], level: int, message: str, status_id: str | None
) -> None:
    status = BridgeStatus(level=level, message=message, status_id=status_id)
    if status_id is not None:
        statuses[:] = [existing for existing in statuses if existing.status_id != status_id]
    statuses.append(status)


def _remove_statuses(statuses: list[BridgeStatus], status_ids: list[str]) -> None:
    ids = set(status_ids)
    statuses[:] = [existing for existing in statuses if existing.status_id not in ids]


async def _fetch_async(url: str, *, connect_timeout: float, discover_seconds: float) -> BridgeInfo:
    client = WebSocketBridgeClient(url, min_retry_delay=0.2, max_retry_delay=1.0)
    server_info_event = asyncio.Event()
    statuses: list[BridgeStatus] = []

    def _mark_ready(_name: str, _caps: list[str], _session: str | None) -> None:
        server_info_event.set()

    def _collect_status(level: int, message: str, status_id: str | None) -> None:
        _append_status(statuses, level, message, status_id)

    client.on_server_info(_mark_ready)
    client.on_status(_collect_status)
    client.on_remove_status(lambda status_ids: _remove_statuses(statuses, status_ids))
    await client.connect()
    try:
        try:
            await asyncio.wait_for(server_info_event.wait(), timeout=connect_timeout)
        except asyncio.TimeoutError as exc:
            raise BridgeFetchError(
                f"Timed out after {connect_timeout:.1f}s waiting for serverInfo from {url}"
            ) from exc
        server_info = client.server_info
        if server_info is None:
            raise BridgeFetchError(f"No serverInfo received from {url}")

        graph_supported = ServerCapabilities.CONNECTION_GRAPH.value in server_info["capabilities"]
        if graph_supported:
            await client.subscribe_connection_graph()

        await asyncio.sleep(discover_seconds)

        return BridgeInfo(
            url=url,
            server_info=server_info,
            channels=tuple(client.channels.values()),
            services=tuple(client.services.values()),
            statuses=tuple(statuses),
            connection_graph=client.connection_graph if graph_supported else None,
        )
    finally:
        await client.disconnect()


def fetch_bridge_info(
    url: str, *, connect_timeout: float = 5.0, discover_seconds: float = 1.5
) -> BridgeInfo:
    """Connect to ``url``, wait for advertise messages to settle, return a snapshot."""
    return asyncio.run(
        _fetch_async(url, connect_timeout=connect_timeout, discover_seconds=discover_seconds)
    )


def bridge_status_to_dict(status: BridgeStatus) -> dict[str, int | str]:
    """JSON-serializable representation of a bridge status."""
    payload: dict[str, int | str] = {
        "op": "status",
        "level": status.level,
        "message": status.message,
    }
    if status.status_id is not None:
        payload["id"] = status.status_id
    return payload


def bridge_to_dict(info: BridgeInfo) -> dict[str, object]:
    """JSON-serializable representation of a `BridgeInfo` (wire-format keys)."""
    payload: dict[str, object] = {
        "url": info.url,
        "server": dict(info.server_info),
        "channels": [dict(ch) for ch in info.channels],
        "services": [dict(svc) for svc in info.services],
        "statuses": [bridge_status_to_dict(s) for s in info.statuses],
    }
    if info.connection_graph is not None:
        graph = info.connection_graph
        payload["connectionGraph"] = {
            "publishedTopics": [dict(t) for t in graph.published_topics],
            "subscribedTopics": [dict(t) for t in graph.subscribed_topics],
            "advertisedServices": [dict(s) for s in graph.advertised_services],
        }
    return payload


def collect_graph_nodes(graph: ConnectionGraph) -> dict[str, dict[str, list[str]]]:
    """Group a connection graph's topics and services by node id."""
    nodes: dict[str, dict[str, list[str]]] = {}

    def bucket(node_id: str) -> dict[str, list[str]]:
        return nodes.setdefault(node_id, {"publishes": [], "subscribes": [], "provides": []})

    for topic in graph.published_topics:
        for publisher_id in topic["publisherIds"]:
            bucket(publisher_id)["publishes"].append(topic["name"])
    for topic in graph.subscribed_topics:
        for subscriber_id in topic["subscriberIds"]:
            bucket(subscriber_id)["subscribes"].append(topic["name"])
    for service in graph.advertised_services:
        for provider_id in service["providerIds"]:
            bucket(provider_id)["provides"].append(service["name"])
    return nodes


def topic_connection_counts(graph: ConnectionGraph) -> dict[str, tuple[int, int]]:
    """Map each graph topic to its publisher and subscriber counts."""
    publishers = {topic["name"]: len(topic["publisherIds"]) for topic in graph.published_topics}
    subscribers = {topic["name"]: len(topic["subscriberIds"]) for topic in graph.subscribed_topics}
    names = set(publishers) | set(subscribers)
    return {name: (publishers.get(name, 0), subscribers.get(name, 0)) for name in names}


def _sort_channels(
    channels: Iterable[ChannelInfo], sort: SortChoice, reverse: bool
) -> list[ChannelInfo]:
    if sort is SortChoice.TOPIC:
        return sorted(channels, key=lambda c: c["topic"], reverse=reverse)
    if sort is SortChoice.ID:
        return sorted(channels, key=lambda c: c["id"], reverse=reverse)
    return sorted(channels, key=lambda c: c.get("schemaName", ""), reverse=reverse)
