"""Tests for the Tailscale address of ``pymcap-cli bridge serve``."""

from __future__ import annotations

import asyncio
import json
import socket
import subprocess
import sys
import textwrap
import time
from typing import TYPE_CHECKING

import pymcap_cli.cmd.bridge._tailscale as tailscale_module
import pytest
from pymcap_cli.cmd.bridge._tailscale import TailscaleError, TailscaleServe, print_qr_code
from rich.console import Console

if TYPE_CHECKING:
    from pathlib import Path

TARGET = "http://127.0.0.1:8767"
OTHER_ENTRY = {
    "TCP": {"443": {"HTTPS": True}},
    "Web": {"recorder.example.ts.net:443": {"Handlers": {"/": {"Proxy": "http://127.0.0.1:3000"}}}},
}
SESSION = {
    "TCP": {"8443": {"HTTPS": True}},
    "Web": {"recorder.example.ts.net:8443": {"Handlers": {"/": {"Proxy": TARGET}}}},
}

# Behaves like the program of Tailscale 1.106: `serve` keeps its entry only while it runs.
FAKE_PROGRAM = """
import json, os, sys, time
from pathlib import Path

folder = Path(__file__).parent
args = sys.argv[1:]
session = folder / "session.json"
config = json.loads((folder / "config.json").read_text())
if args == ["status", "--json"]:
    if (folder / "stopped").exists():
        sys.exit("failed to connect to local tailscaled; it doesn't appear to be running")
    print((folder / "status.json").read_text())
elif args == ["serve", "status", "--json"]:
    if session.exists():
        entry = json.loads(session.read_text())
        try:
            os.kill(entry.pop("pid"), 0)
            config["Foreground"] = {"ab12": entry}
        except ProcessLookupError:
            pass
    print(json.dumps(config))
else:
    if (folder / "refusal").exists():
        sys.exit((folder / "refusal").read_text())
    command, option, target = args
    assert command == "serve"
    port = option.removeprefix("--https=")
    host = json.loads((folder / "status.json").read_text())["Self"]["DNSName"].rstrip(".")
    entry = {
        "pid": os.getpid(),
        "TCP": {port: {"HTTPS": True}},
        "Web": {f"{host}:{port}": {"Handlers": {"/": {"Proxy": target}}}},
    }
    new = folder / "session.new"
    new.write_text(json.dumps(entry))
    new.rename(session)
    while not (folder / "stopped").exists():
        time.sleep(0.02)
"""


class FakeTailscale:
    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.stopped = folder / "stopped"
        folder.mkdir()
        self.write_status()
        self.write_config({})
        program = folder / "tailscale"
        program.write_text(f"#!{sys.executable}\n{FAKE_PROGRAM}")
        program.chmod(0o755)

    def write_status(
        self,
        state: str = "Running",
        cert_domains: tuple[str, ...] = ("recorder.example.ts.net",),
    ) -> None:
        status = {
            "BackendState": state,
            "Self": {"DNSName": "recorder.example.ts.net.", "TailscaleIPs": ["127.0.0.1"]},
            "CertDomains": list(cert_domains) or None,
        }
        (self.folder / "status.json").write_text(json.dumps(status))

    def write_config(self, config: dict[str, object]) -> None:
        (self.folder / "config.json").write_text(json.dumps(config))

    def served(self) -> dict[str, dict[str, object]] | None:
        """The entry of a `tailscale serve` that still runs."""
        output = subprocess.run(
            [self.folder / "tailscale", "serve", "status", "--json"],
            check=True,
            capture_output=True,
        ).stdout
        return json.loads(output).get("Foreground", {}).get("ab12")

    def refuse(self, reason: str) -> None:
        (self.folder / "refusal").write_text(reason)


@pytest.fixture
def tailscale(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FakeTailscale:
    fake = FakeTailscale(tmp_path / "bin")
    monkeypatch.setenv("PATH", str(fake.folder))
    monkeypatch.setattr(tailscale_module, "_has_local_server", lambda _address, _port: False)
    return fake


def test_tailscale_serve_adds_its_entry_until_stopped(tailscale: FakeTailscale) -> None:
    serve = TailscaleServe(TARGET)
    entry = tailscale.served()
    serve.stop()

    assert serve.url == "https://recorder.example.ts.net/"
    assert entry == {
        "TCP": {"443": {"HTTPS": True}},
        "Web": {"recorder.example.ts.net:443": {"Handlers": {"/": {"Proxy": TARGET}}}},
    }
    assert tailscale.served() is None


@pytest.mark.parametrize(
    "config",
    [
        pytest.param(OTHER_ENTRY, id="served"),
        pytest.param({"AllowFunnel": {"recorder.example.ts.net:443": True}}, id="public"),
        pytest.param({"TCP": None, "Foreground": {"cd34": OTHER_ENTRY}}, id="other-session"),
    ],
)
def test_tailscale_serve_leaves_used_ports_alone(
    tailscale: FakeTailscale, config: dict[str, object]
) -> None:
    tailscale.write_config(config)

    serve = TailscaleServe(TARGET)
    entry = tailscale.served()
    serve.stop()

    assert serve.url == "https://recorder.example.ts.net:8443/"
    assert entry == SESSION


def test_tailscale_serve_leaves_the_port_of_a_local_server_alone(
    tailscale: FakeTailscale, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.undo()
    monkeypatch.setenv("PATH", str(tailscale.folder))
    with socket.create_server(("127.0.0.1", 0)) as server, socket.socket() as unused:
        unused.bind(("127.0.0.1", 0))
        ports = (server.getsockname()[1], unused.getsockname()[1])
        monkeypatch.setattr(tailscale_module, "_HTTPS_PORTS", ports)
        serve = TailscaleServe(TARGET)
        serve.stop()

    assert serve.url == f"https://recorder.example.ts.net:{ports[1]}/"


def test_tailscale_serve_reports_when_no_port_is_free(tailscale: FakeTailscale) -> None:
    tailscale.write_config({"TCP": {"443": {}, "8443": {}, "10443": {}}})
    with pytest.raises(TailscaleError, match="443, 8443, 10443 of this machine are all in use"):
        TailscaleServe(TARGET)


def test_tailscale_serve_reports_missing_program(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setattr(tailscale_module, "_MACOS_APP_PROGRAM", str(tmp_path / "Tailscale"))
    with pytest.raises(TailscaleError, match="isn't installed"):
        TailscaleServe(TARGET)


def test_tailscale_serve_finds_the_program_of_the_macos_app(
    tailscale: FakeTailscale, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(tailscale_module, "_MACOS_APP_PROGRAM", str(tailscale.folder / "tailscale"))
    serve = TailscaleServe(TARGET)
    serve.stop()
    assert serve.url == "https://recorder.example.ts.net/"


@pytest.mark.parametrize(
    ("state", "message"),
    [
        ("NeedsLogin", "isn't signed in"),
        ("Stopped", "is turned off"),
        ("NeedsMachineAuth", "still needs approval"),
        ("Starting", r"isn't connected yet \(state: Starting\)"),
    ],
)
def test_tailscale_serve_reports_the_connection_state(
    tailscale: FakeTailscale, state: str, message: str
) -> None:
    tailscale.write_status(state)
    with pytest.raises(TailscaleError, match=message):
        TailscaleServe(TARGET)


def test_tailscale_serve_reports_missing_https_certificates(tailscale: FakeTailscale) -> None:
    tailscale.write_status(cert_domains=())
    with pytest.raises(TailscaleError, match="HTTPS certificates are off"):
        TailscaleServe(TARGET)


def test_tailscale_serve_reports_a_daemon_that_is_not_running(tailscale: FakeTailscale) -> None:
    tailscale.stopped.touch()
    with pytest.raises(TailscaleError, match="isn't running: failed to connect"):
        TailscaleServe(TARGET)


@pytest.mark.usefixtures("tailscale")
def test_tailscale_serve_reports_a_program_that_does_not_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def time_out(*_args: object, **_kwargs: object) -> None:
        raise subprocess.TimeoutExpired("tailscale", 20)

    monkeypatch.setattr(subprocess, "run", time_out)
    with pytest.raises(TailscaleError, match="doesn't answer"):
        TailscaleServe(TARGET)


def test_tailscale_serve_reports_why_tailscale_refuses(tailscale: FakeTailscale) -> None:
    tailscale.refuse("Access denied: serve config denied")
    with pytest.raises(TailscaleError, match="Access denied: serve config denied"):
        TailscaleServe(TARGET)


def test_tailscale_serve_ends_when_its_process_is_killed(tailscale: FakeTailscale) -> None:
    script = textwrap.dedent(
        f"""
        import os, signal
        import pymcap_cli.cmd.bridge._tailscale as tailscale_module

        tailscale_module._has_local_server = lambda _address, _port: False
        tailscale_module.TailscaleServe({TARGET!r})
        print("serving", flush=True)
        os.kill(os.getpid(), signal.SIGKILL)
        """
    )
    result = subprocess.run([sys.executable, "-c", script], check=False, capture_output=True)

    assert result.returncode == -9, result.stderr.decode()
    assert result.stdout == b"serving\n"
    deadline = time.monotonic() + 10
    while tailscale.served() is not None and time.monotonic() < deadline:
        time.sleep(0.02)
    assert tailscale.served() is None


def test_tailscale_serve_keep_running_returns_after_a_tailscale_restart(
    tailscale: FakeTailscale,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(tailscale_module, "_CHECK_INTERVAL_SECONDS", 0.05)

    async def wait_for_output(text: str) -> str:
        output = ""
        for _ in range(200):
            await asyncio.sleep(0.05)
            output += capsys.readouterr().out
            if text in output:
                return output
        raise AssertionError(output)

    async def restart_tailscale(serve: TailscaleServe) -> tuple[str, str]:
        task = asyncio.create_task(serve.keep_running())
        tailscale.stopped.touch()
        lost = await wait_for_output("Trying again.")
        await asyncio.sleep(0.3)
        tailscale.stopped.unlink()
        back = await wait_for_output("https://recorder.example.ts.net/")
        task.cancel()
        return lost, back

    serve = TailscaleServe(TARGET)
    lost, back = asyncio.run(restart_tailscale(serve))
    entry = tailscale.served()
    serve.stop()

    assert "Tailscale isn't running" in lost
    assert "Trying again." not in back
    assert entry is not None
    assert tailscale.served() is None


def test_print_qr_code_draws_dark_on_light(monkeypatch: pytest.MonkeyPatch) -> None:
    console = Console(record=True, width=80, force_terminal=True, color_system="truecolor")
    monkeypatch.setattr(tailscale_module, "console", console)

    print_qr_code("https://recorder.example.ts.net/")

    text = console.export_text(clear=False)
    lines = text.splitlines()
    # Version 2 holds 32 characters in 25 modules, plus a margin of 2 on each side, and a line
    # shows two rows.
    assert len(lines) == 15
    assert {len(line) for line in lines} == {29}
    # The finder pattern in the top left corner, by the QR code standard.
    assert [line[2:9] for line in lines[1:5]] == ["█▀▀▀▀▀█", "█ ███ █", "█ ▀▀▀ █", "▀▀▀▀▀▀▀"]
    assert "color: #000000; background-color: #ffffff" in console.export_html(inline_styles=True)
