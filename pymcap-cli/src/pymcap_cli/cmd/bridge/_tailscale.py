"""Make a local HTTP server reachable from the other devices of a Tailscale network."""

from __future__ import annotations

import asyncio
import json
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, TypedDict

import segno
from rich.markup import escape
from rich.text import Text

from pymcap_cli.cmd.bridge._shared import console

if TYPE_CHECKING:
    from collections.abc import Iterator

_MACOS_APP_PROGRAM = "/Applications/Tailscale.app/Contents/MacOS/Tailscale"
_HTTPS_PORTS = (443, 8443, 10443)
_START_TIMEOUT_SECONDS = 20.0
_ANSWER_TIMEOUT_SECONDS = 10.0
_CHECK_INTERVAL_SECONDS = 5.0

_STATE_PROBLEMS = {
    "NeedsLogin": "Tailscale isn't signed in. Run `tailscale up`, then start again.",
    "NeedsMachineAuth": (
        "This machine still needs approval in your Tailscale network: "
        "https://login.tailscale.com/admin/machines"
    ),
    "Stopped": "Tailscale is turned off. Run `tailscale up`, then start again.",
}

# Tailscale drops the entry as soon as `tailscale serve` ends. This process ends it when its input
# closes, which also happens when the server is killed and can't clean up. It leads a process group,
# because `tailscale` can be a script that starts the real program, such as on macOS.
_GUARD = """
import os, signal, subprocess, sys, threading
child = subprocess.Popen(sys.argv[1:], stdin=subprocess.DEVNULL)
def end_with_parent():
    os.read(0, 1)
    if os.name == "posix":
        os.killpg(0, signal.SIGKILL)
    child.kill()
threading.Thread(target=end_with_parent, daemon=True).start()
child.wait()
"""


class TailscaleError(Exception):
    """Tailscale can't make the server reachable, with a message for the user."""


class _Self(TypedDict):
    DNSName: str
    TailscaleIPs: list[str]


class _Status(TypedDict):
    BackendState: str
    Self: _Self
    CertDomains: list[str] | None


class _Handler(TypedDict, total=False):
    Proxy: str


class _WebServer(TypedDict, total=False):
    Handlers: dict[str, _Handler]


class _ServeConfig(TypedDict, total=False):
    TCP: dict[str, dict[str, bool | str]]
    Web: dict[str, _WebServer]
    AllowFunnel: dict[str, bool]
    Foreground: dict[str, _ServeConfig]


def _find_program() -> str:
    program = shutil.which("tailscale")
    if program is None and sys.platform == "darwin" and Path(_MACOS_APP_PROGRAM).exists():
        program = _MACOS_APP_PROGRAM
    if program is None:
        raise TailscaleError(
            "Tailscale isn't installed. Get it from https://tailscale.com/download and sign in, "
            "then start again."
        )
    return program


def _run(program: str, *args: str) -> str:
    try:
        result = subprocess.run(  # noqa: S603
            [program, *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=_ANSWER_TIMEOUT_SECONDS,
            check=False,
        )
    except subprocess.TimeoutExpired:
        raise TailscaleError("Tailscale doesn't answer.") from None
    except OSError as exc:  # such as during an update
        raise TailscaleError(f"Tailscale can't be started: {exc}") from None
    if result.returncode != 0:
        raise TailscaleError(f"Tailscale isn't running: {result.stderr.strip()}")
    return result.stdout


def _unexpected_answer(answer: str) -> TailscaleError:
    return TailscaleError(f"Tailscale gave an unexpected answer: {answer[:200]!r}")


def _read_status(program: str) -> _Status:
    answer = _run(program, "status", "--json")
    try:
        status: _Status = json.loads(answer)
    except ValueError:
        raise _unexpected_answer(answer) from None
    state = status["BackendState"]
    if state != "Running":
        raise TailscaleError(
            _STATE_PROBLEMS.get(state, f"Tailscale isn't connected yet (state: {state}).")
        )
    if not status.get("CertDomains"):
        raise TailscaleError(
            "HTTPS certificates are off in your Tailscale network. Turn on MagicDNS and "
            "HTTPS Certificates at https://login.tailscale.com/admin/dns, then start again."
        )
    return status


def _read_serve_config(program: str) -> _ServeConfig:
    answer = _run(program, "serve", "status", "--json")
    try:
        config: _ServeConfig = json.loads(answer)
    except ValueError:
        raise _unexpected_answer(answer) from None
    return config


def _used_ports(config: _ServeConfig) -> Iterator[int]:
    for port in config.get("TCP") or {}:
        yield int(port)
    # A port open to the internet must never carry the recordings, whatever else is set on it.
    for address in config.get("AllowFunnel") or {}:
        yield int(address.rpartition(":")[2])
    for session in (config.get("Foreground") or {}).values():
        yield from _used_ports(session)


def _has_local_server(address: str, port: int) -> bool:
    """Whether a program on this machine serves the port, which Tailscale would take over."""
    try:
        with socket.create_connection((address, port), timeout=0.5):
            return True
    except OSError:
        return False


def _choose_port(program: str, address: str) -> int:
    used = set(_used_ports(_read_serve_config(program)))
    for port in _HTTPS_PORTS:
        if port not in used and not _has_local_server(address, port):
            return port
    ports = ", ".join(map(str, _HTTPS_PORTS))
    raise TailscaleError(
        f"The ports {ports} of this machine are all in use. "
        "`tailscale serve status` shows what Tailscale serves."
    )


def _is_serving(config: _ServeConfig, address: str, target: str) -> bool:
    return any(
        session.get("Web", {}).get(address, {}).get("Handlers", {}).get("/", {}).get("Proxy")
        == target
        for session in (config.get("Foreground") or {}).values()
    )


class TailscaleServe:
    """An HTTPS address in the user's Tailscale network, but never on the internet.

    It exists until ``stop`` or the end of this process, and leaves all other addresses that
    Tailscale serves alone.
    """

    def __init__(self, target: str) -> None:
        self._target = target
        self._program = _find_program()
        self._is_stopping = threading.Event()
        self._process_lock = threading.Lock()
        self._process: subprocess.Popen[bytes] | None = None
        self.url = self._start()

    def _start(self) -> str:
        this_machine = _read_status(self._program)["Self"]
        host = this_machine["DNSName"].rstrip(".")
        port = _choose_port(self._program, this_machine["TailscaleIPs"][0])
        with tempfile.TemporaryFile() as output:
            with self._process_lock:
                if self._is_stopping.is_set():
                    raise TailscaleError("The server is stopping.")
                process = subprocess.Popen(  # noqa: S603
                    [
                        sys.executable,
                        "-c",
                        _GUARD,
                        self._program,
                        "serve",
                        f"--https={port}",
                        self._target,
                    ],
                    stdin=subprocess.PIPE,
                    stdout=output,
                    stderr=output,
                    # Ctrl-C in the terminal is for the server, which then stops this.
                    start_new_session=True,
                )
                self._process = process
            is_serving = False
            try:
                deadline = time.monotonic() + _START_TIMEOUT_SECONDS
                while not is_serving and process.poll() is None and time.monotonic() < deadline:
                    if self._is_stopping.wait(0.1):
                        break
                    is_serving = _is_serving(
                        _read_serve_config(self._program), f"{host}:{port}", self._target
                    )
            finally:
                if not is_serving:
                    with self._process_lock:
                        _end(process)
            if not is_serving:
                output.seek(0)
                reason = output.read().decode(errors="replace").strip()
                raise TailscaleError(f"Tailscale can't serve the catalog: {reason}")
        return f"https://{host}/" if port == 443 else f"https://{host}:{port}/"

    async def keep_running(self) -> None:
        """Start again whenever Tailscale restarted, such as after an update."""
        has_warned = False
        while True:
            await asyncio.sleep(_CHECK_INTERVAL_SECONDS)
            if self._process is not None and self._process.poll() is None:
                continue
            try:
                url = await asyncio.to_thread(self._start)
            except TailscaleError as exc:
                if not has_warned:
                    console.print(
                        f"[yellow]Warning:[/] {escape(str(exc))} Trying again.", soft_wrap=True
                    )
                    has_warned = True
                continue
            has_warned = False
            if url == self.url:
                console.print(f"[green]Reachable over Tailscale again at[/] [bold]{url}[/]")
            else:
                self.url = url
                print_link(url)

    def stop(self) -> None:
        """Remove the address. ``keep_running`` doesn't bring it back."""
        with self._process_lock:
            self._is_stopping.set()
            if self._process is not None:
                _end(self._process)


def _end(process: subprocess.Popen[bytes]) -> None:
    if process.poll() is None:
        process.communicate(b"\n")


def print_link(url: str) -> None:
    console.print(
        f"[green]Every device in your Tailscale network can open the catalog at[/] [bold]{url}[/]",
        soft_wrap=True,
    )
    if console.is_terminal:
        print_qr_code(url)


def print_qr_code(url: str) -> None:
    """Draw a QR code in its own colors, so it can be scanned on dark and light terminals."""
    rows = [list(row) for row in segno.make(url, micro=False).matrix_iter(border=2)]
    if len(rows) % 2:
        rows.append([0] * len(rows[0]))
    blocks = {(0, 0): " ", (1, 0): "▀", (0, 1): "▄", (1, 1): "█"}
    for top, bottom in zip(rows[::2], rows[1::2], strict=True):
        line = "".join(
            blocks[bool(upper), bool(lower)] for upper, lower in zip(top, bottom, strict=True)
        )
        console.print(Text(line, style="#000000 on #ffffff", no_wrap=True))
