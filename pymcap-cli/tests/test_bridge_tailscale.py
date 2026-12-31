"""Tests for the Tailscale address of ``pymcap-cli bridge serve``."""

from __future__ import annotations

import asyncio
import json
import socket
import subprocess
import sys
import textwrap
import threading
import time
from typing import TYPE_CHECKING

import pymcap_cli.cmd.bridge._tailscale as tailscale_module
import pytest
from pymcap_cli.cmd.bridge._tailscale import (
    TailscaleError,
    TailscaleServe,
    print_link,
    print_qr_code,
)
from rich.console import Console

if TYPE_CHECKING:
    from collections.abc import Callable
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
import fcntl, json, sys, time
from pathlib import Path

folder = Path(__file__).parent
args = sys.argv[1:]
session = folder / "session.json"
config = json.loads((folder / "config.json").read_text())
if (folder / "silent").exists():
    time.sleep(60)
if args == ["status", "--json"]:
    if (folder / "stopped").exists():
        sys.exit("failed to connect to local tailscaled; it doesn't appear to be running")
    print((folder / "status.json").read_text())
elif args == ["serve", "status", "--json"]:
    if session.exists():
        with session.open() as file:
            try:
                fcntl.flock(file, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:  # held by a running `serve`
                config["Foreground"] = {"ab12": json.load(file)}
    print(json.dumps(config))
else:
    (folder / "started").touch()
    while (folder / "slow").exists():
        time.sleep(0.02)
    if (folder / "refusal").exists():
        sys.exit((folder / "refusal").read_text())
    command, option, target = args
    assert command == "serve"
    port = option.removeprefix("--https=")
    host = json.loads((folder / "status.json").read_text())["Self"]["DNSName"].rstrip(".")
    entry = {
        "TCP": {port: {"HTTPS": True}},
        "Web": {f"{host}:{port}": {"Handlers": {"/": {"Proxy": target}}}},
    }
    new = folder / "session.new"
    file = new.open("w")
    fcntl.flock(file, fcntl.LOCK_EX)
    json.dump(entry, file)
    file.flush()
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
        self.program = folder / "tailscale"
        self.program.write_text(f"#!{sys.executable}\n{FAKE_PROGRAM}")
        self.program.chmod(0o755)

    def write_status(
        self,
        state: str = "Running",
        cert_domains: tuple[str, ...] = ("recorder.example.ts.net",),
    ) -> None:
        status = {
            "BackendState": state,
            "Self": {
                "DNSName": "recorder.example.ts.net.",
                "TailscaleIPs": ["127.0.0.1", "::1"],
            },
            "CertDomains": list(cert_domains) or None,
        }
        (self.folder / "status.json").write_text(json.dumps(status))

    def write_config(self, config: dict[str, object]) -> None:
        new = self.folder / "config.new"
        new.write_text(json.dumps(config))
        new.rename(self.folder / "config.json")

    def served(self) -> dict[str, dict[str, object]] | None:
        """The entry of a `tailscale serve` that still runs."""
        output = subprocess.run(
            [self.folder / "tailscale", "serve", "status", "--json"],
            check=True,
            capture_output=True,
        ).stdout
        return json.loads(output).get("Foreground", {}).get("ab12")

    def has_ended(self) -> bool:
        """Whether nothing is served, once the system has cleaned up a killed process."""
        deadline = time.monotonic() + 10
        while self.served() is not None and time.monotonic() < deadline:
            time.sleep(0.02)
        return self.served() is None

    def wrap_in_script(self) -> None:
        """Like the `tailscale` that the macOS app installs."""
        real = self.program.rename(self.folder / "real")
        self.program.write_text(f'#!/bin/sh\n{real} "$@"\n')
        self.program.chmod(0o755)

    def refuse(self, reason: str) -> None:
        (self.folder / "refusal").write_text(reason)


@pytest.fixture
def tailscale(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FakeTailscale:
    fake = FakeTailscale(tmp_path / "bin")
    monkeypatch.setenv("PATH", str(fake.folder))
    monkeypatch.setattr(tailscale_module, "_has_local_server", lambda _address, _port: False)
    return fake


@pytest.mark.parametrize("is_wrapped", [False, True])
def test_tailscale_serve_adds_its_entry_until_stopped(
    tailscale: FakeTailscale, is_wrapped: bool
) -> None:
    if is_wrapped:
        tailscale.wrap_in_script()
    serve = TailscaleServe(TARGET)
    entry = tailscale.served()
    serve.stop()

    assert serve.url == "https://recorder.example.ts.net/"
    assert entry == {
        "TCP": {"443": {"HTTPS": True}},
        "Web": {"recorder.example.ts.net:443": {"Handlers": {"/": {"Proxy": TARGET}}}},
    }
    assert tailscale.has_ended()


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


def test_tailscale_serve_reports_a_program_that_does_not_answer(
    tailscale: FakeTailscale, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(tailscale_module, "_ANSWER_TIMEOUT_SECONDS", 0.1)
    (tailscale.folder / "silent").touch()
    with pytest.raises(TailscaleError, match="doesn't answer"):
        TailscaleServe(TARGET)


def test_tailscale_serve_reports_a_start_without_an_answer(
    tailscale: FakeTailscale, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(tailscale_module, "_START_TIMEOUT_SECONDS", 0.5)
    (tailscale.folder / "slow").touch()
    with pytest.raises(TailscaleError, match="can't serve the catalog: it doesn't answer"):
        TailscaleServe(TARGET)


def test_tailscale_serve_ignores_modules_in_the_current_directory(
    tailscale: FakeTailscale, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "signal.py").write_text("raise SystemExit('imported')")
    monkeypatch.chdir(tmp_path)
    serve = TailscaleServe(TARGET)
    entry = tailscale.served()
    serve.stop()
    assert entry is not None


def test_tailscale_serve_reports_why_tailscale_refuses(tailscale: FakeTailscale) -> None:
    tailscale.refuse("Access denied: serve config denied")
    with pytest.raises(TailscaleError, match="Access denied: serve config denied"):
        TailscaleServe(TARGET)


def test_tailscale_serve_reports_a_program_that_cannot_run(tailscale: FakeTailscale) -> None:
    tailscale.program.write_text("#!/missing/interpreter\n")
    with pytest.raises(TailscaleError, match="can't be started"):
        TailscaleServe(TARGET)


@pytest.mark.parametrize("file", ["status.json", "config.json"])
def test_tailscale_serve_reports_an_answer_that_is_not_json(
    tailscale: FakeTailscale, file: str
) -> None:
    command = '"status"' if file == "status.json" else '"serve"'
    tailscale.program.write_text(
        FAKE_PROGRAM.replace(
            "session = folder",
            f"if args[0] == {command}: sys.exit(print('Warning'))\nsession = folder",
        )
    )
    tailscale.program.write_text(f"#!{sys.executable}\n{tailscale.program.read_text()}")
    with pytest.raises(TailscaleError, match="unexpected answer: 'Warning"):
        TailscaleServe(TARGET)


@pytest.mark.parametrize("is_wrapped", [False, True])
def test_tailscale_serve_ends_when_its_process_is_killed(
    tailscale: FakeTailscale, is_wrapped: bool
) -> None:
    if is_wrapped:
        tailscale.wrap_in_script()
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
    assert tailscale.has_ended()


@pytest.mark.parametrize("taken", ["127.0.0.1", "::1"])
@pytest.mark.usefixtures("tailscale")
def test_tailscale_serve_leaves_a_port_used_on_any_address(
    monkeypatch: pytest.MonkeyPatch, taken: str
) -> None:
    monkeypatch.setattr(
        tailscale_module,
        "_has_local_server",
        lambda address, port: (address, port) == (taken, 443),
    )
    serve = TailscaleServe(TARGET)
    serve.stop()

    assert serve.url == "https://recorder.example.ts.net:8443/"


def _wait_until(condition: Callable[[], bool]) -> None:
    deadline = time.monotonic() + 10
    while not condition():
        assert time.monotonic() < deadline
        time.sleep(0.02)


async def _wait_for_output(capsys: pytest.CaptureFixture[str], text: str) -> str:
    output = ""
    for _ in range(200):
        await asyncio.sleep(0.05)
        output += capsys.readouterr().out
        if text in output:
            return output
    raise AssertionError(output)


@pytest.mark.parametrize(
    ("config", "message"),
    [
        ({}, "Reachable over Tailscale again at https://recorder.example.ts.net/\n"),
        (OTHER_ENTRY, "can open the catalog at https://recorder.example.ts.net:8443/\n"),
    ],
)
def test_tailscale_serve_keep_running_returns_after_a_tailscale_update(
    tailscale: FakeTailscale,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    config: dict[str, object],
    message: str,
) -> None:
    monkeypatch.setattr(tailscale_module, "_CHECK_INTERVAL_SECONDS", 0.05)

    async def update_tailscale(serve: TailscaleServe) -> tuple[str, str]:
        task = asyncio.create_task(serve.keep_running())
        removed = tailscale.program.rename(tailscale.folder / "removed")
        tailscale.stopped.touch()
        lost = await _wait_for_output(capsys, "trying again:")
        removed.rename(tailscale.program)
        back = await _wait_for_output(capsys, "Tailscale isn't running")
        await asyncio.sleep(0.3)  # more attempts, which must not repeat it
        tailscale.write_config(config)
        tailscale.stopped.unlink()
        back += await _wait_for_output(capsys, message)
        task.cancel()
        return lost, back

    serve = TailscaleServe(TARGET)
    lost, back = asyncio.run(update_tailscale(serve))
    entry = tailscale.served()
    serve.stop()

    assert "Tailscale can't be started" in lost
    # Another problem is told too, but only once, not at each of the attempts.
    assert back.count("trying again:") == back.count("Tailscale isn't running") == 1
    assert entry is not None
    assert tailscale.has_ended()


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (OSError("No space left on device"), "No space left on device"),
        (TimeoutError(), "TimeoutError()"),
    ],
)
def test_tailscale_serve_keep_running_tries_again_after_any_error(
    tailscale: FakeTailscale,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    error: Exception,
    message: str,
) -> None:
    monkeypatch.setattr(tailscale_module, "_CHECK_INTERVAL_SECONDS", 0.05)

    def fail() -> None:
        raise error

    async def restart(serve: TailscaleServe) -> None:
        serve_again = serve._start
        monkeypatch.setattr(serve, "_start", fail)
        task = asyncio.create_task(serve.keep_running())
        tailscale.stopped.touch()
        await _wait_for_output(capsys, f"trying again: {message}\n")
        tailscale.stopped.unlink()
        monkeypatch.setattr(serve, "_start", serve_again)
        await _wait_for_output(capsys, "Reachable over Tailscale again")
        task.cancel()

    serve = TailscaleServe(TARGET)
    asyncio.run(restart(serve))
    serve.stop()


@pytest.mark.parametrize("moment", ["status", "port", "serve"])
def test_tailscale_serve_stop_ends_a_restart(
    tailscale: FakeTailscale, monkeypatch: pytest.MonkeyPatch, moment: str
) -> None:
    monkeypatch.setattr(tailscale_module, "_CHECK_INTERVAL_SECONDS", 0.05)
    started = tailscale.folder / "started"
    is_choosing, has_stopped = threading.Event(), threading.Event()

    def wait_for_stop(_address: str, _port: int) -> bool:
        is_choosing.set()
        return not has_stopped.wait(10)

    async def stop_during_restart(serve: TailscaleServe) -> None:
        started.unlink()
        tailscale.stopped.touch()
        assert serve._process is not None
        serve._process.wait(10)
        tailscale.stopped.unlink()
        if moment == "status":
            (tailscale.folder / "silent").touch()
        elif moment == "port":
            monkeypatch.setattr(tailscale_module, "_has_local_server", wait_for_stop)
        else:
            (tailscale.folder / "slow").touch()
        task = asyncio.create_task(serve.keep_running())
        if moment == "status":
            await asyncio.sleep(0.5)
        else:
            condition = is_choosing.is_set if moment == "port" else started.exists
            await asyncio.to_thread(_wait_until, condition)
        task.cancel()
        serve.stop()
        has_stopped.set()

    serve = TailscaleServe(TARGET)
    begin = time.monotonic()
    asyncio.run(stop_during_restart(serve))
    duration_s = time.monotonic() - begin
    (tailscale.folder / "silent").unlink(missing_ok=True)

    assert duration_s < 8
    assert started.exists() == (moment == "serve")
    assert tailscale.has_ended()


def test_print_link_adds_a_qr_code_only_on_a_terminal(monkeypatch: pytest.MonkeyPatch) -> None:
    outputs: list[str] = []
    for is_terminal in (False, True):
        console = Console(record=True, width=80, force_terminal=is_terminal)
        monkeypatch.setattr(tailscale_module, "console", console)
        print_link("https://recorder.example.ts.net/")
        outputs.append(console.export_text())

    assert all("at https://recorder.example.ts.net/\n" in output for output in outputs)
    assert ["█" in output for output in outputs] == [False, True]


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
