"""Tests for the addresses and links the bridge servers print."""

from __future__ import annotations

import socket

import pymcap_cli.cmd.bridge._shared as shared_module
import pytest
from pymcap_cli.cmd.bridge._shared import create_digitalis_url, describe_host, display_hosts


def _fake_interfaces(monkeypatch: pytest.MonkeyPatch, addresses: dict[str, str]) -> None:
    fcntl = pytest.importorskip("fcntl")

    def ioctl(_fd: int, _request: int, argument: bytes) -> bytes:
        name = argument.rstrip(b"\0").decode()
        if name not in addresses:
            raise OSError("no IPv4 address")
        return bytes(20) + socket.inet_aton(addresses[name]) + bytes(232)

    monkeypatch.setattr(shared_module.sys, "platform", "linux")
    monkeypatch.setattr(fcntl, "ioctl", ioctl)
    monkeypatch.setattr(
        socket, "if_nameindex", lambda: list(enumerate(["ipv6only", *addresses], start=1))
    )


def test_display_hosts_lists_every_interface_except_container_bridges(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_interfaces(
        monkeypatch,
        {
            "lo": "127.0.0.1",
            "eth0": "192.0.2.10",
            "wlan0": "198.51.100.7",
            "tailscale0": "100.101.102.103",
            "docker0": "172.17.0.1",
            "br-1234": "172.18.0.1",
        },
    )
    # No default route, and a hostname that resolves to loopback and a container bridge.
    monkeypatch.setattr(shared_module, "_probe_route", lambda _family, _target: None)
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda *_args: [
            (socket.AF_INET, 0, 0, "", (address, 0)) for address in ("127.0.1.1", "172.17.0.1")
        ],
    )

    assert display_hosts("0.0.0.0") == [  # noqa: S104
        "localhost",
        "100.101.102.103",
        "192.0.2.10",
        "198.51.100.7",
    ]


def test_display_hosts_lists_only_ipv6_for_an_ipv6_bind(monkeypatch: pytest.MonkeyPatch) -> None:
    routes = {"2001:db8::": "2001:db8::10", "fd7a:115c:a1e0::53": "fd7a:115c:a1e0::1"}
    monkeypatch.setattr(shared_module, "_probe_route", lambda _family, target: routes[target[0]])

    assert display_hosts("::") == ["[::1]", "[2001:db8::10]", "[fd7a:115c:a1e0::1]"]


@pytest.mark.parametrize(
    ("host", "expected"),
    [
        ("localhost", "This machine"),
        ("127.0.0.1", "This machine"),
        ("[::1]", "This machine"),
        ("192.0.2.10", "Network"),
        ("100.101.102.103", "Tailscale"),
        ("robot.example", "Network"),
        ("[2001:db8::1]", "Network"),
        ("[fd7a:115c:a1e0::1]", "Tailscale"),
    ],
)
def test_describe_host_names_the_network(host: str, expected: str) -> None:
    assert describe_host(host) == expected


def test_create_digitalis_url_escapes_nested_url() -> None:
    assert create_digitalis_url(
        {"ds": "foxglove-websocket", "ds.url": "https://192.0.2.10:8766/#sha256=ab"}
    ) == (
        "https://digitalis.marko.im/?ds=foxglove-websocket"
        "&ds.url=https%3A%2F%2F192.0.2.10%3A8766%2F%23sha256%3Dab"
    )
