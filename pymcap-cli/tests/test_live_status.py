"""Tests for the live status display shared by bridge commands."""

from __future__ import annotations

import asyncio
import io
import logging
import threading
from typing import TYPE_CHECKING

import pymcap_cli.log_setup as log_setup
import pytest
from pymcap_cli.cmd.bridge._live_status import show_live_status
from rich.console import Console
from rich.text import Text

if TYPE_CHECKING:
    from collections.abc import Generator

logger = logging.getLogger("pymcap_cli.test_live_status")


class _StalledTerminal(io.StringIO):
    """Block writes like a terminal behind a stalled SSH connection."""

    def __init__(self) -> None:
        super().__init__()
        self.is_flowing = threading.Event()
        self.has_blocked = threading.Event()

    def write(self, text: str) -> int:
        if not self.is_flowing.is_set():
            self.has_blocked.set()
            self.is_flowing.wait(timeout=10)
        return super().write(text)


def _create_console(file: io.StringIO, *, is_terminal: bool = True) -> Console:
    return Console(file=file, force_terminal=is_terminal, width=80, height=20, _environ={})


@pytest.fixture
def stderr_terminal(monkeypatch: pytest.MonkeyPatch) -> Generator[io.StringIO, None, None]:
    package_logger = logging.getLogger("pymcap_cli")
    handlers, level, propagate = (
        list(package_logger.handlers),
        package_logger.level,
        package_logger.propagate,
    )
    stderr = io.StringIO()
    monkeypatch.setattr(log_setup, "ERR", _create_console(stderr))
    log_setup.setup_logging()
    yield stderr
    package_logger.handlers = handlers
    package_logger.level = level
    package_logger.propagate = propagate


async def _wait_for_text(file: io.StringIO, text: str) -> None:
    for _ in range(200):
        if text in file.getvalue():
            return
        await asyncio.sleep(0.01)
    raise AssertionError(f"{text!r} was not written")


def test_show_live_status_draws_log_lines_above_the_status(stderr_terminal: io.StringIO) -> None:
    async def run() -> str:
        output = io.StringIO()
        done = asyncio.Event()
        task = asyncio.create_task(
            show_live_status(_create_console(output), lambda: Text("top\nbottom"), done)
        )
        await _wait_for_text(output, "bottom")
        output.truncate(0)
        output.seek(0)
        logger.info("client connected")
        await _wait_for_text(output, "bottom")
        written = output.getvalue()
        done.set()
        await task
        return written

    written = asyncio.run(run())
    # Both status lines are erased before the log line, and drawn again after it.
    erased, _, redrawn = written.partition("client connected")
    assert erased.count("\x1b[2K") == 2
    assert "top" in redrawn
    assert stderr_terminal.getvalue() == ""


def test_show_live_status_writes_nothing_while_unchanged() -> None:
    async def run() -> None:
        output = io.StringIO()
        done = asyncio.Event()
        status = "first"
        calls = 0
        was_polled = asyncio.Event()

        def create_status() -> Text:
            nonlocal calls
            calls += 1
            if calls == 6:
                was_polled.set()
            return Text(status)

        task = asyncio.create_task(
            show_live_status(_create_console(output), create_status, done, interval=0.01)
        )
        await _wait_for_text(output, "first")
        written = output.getvalue()
        await asyncio.wait_for(was_polled.wait(), timeout=5)
        assert output.getvalue() == written

        status = "second"
        await _wait_for_text(output, "second")
        status = "last"
        done.set()
        await task
        assert "last" in output.getvalue()

    asyncio.run(run())


@pytest.mark.usefixtures("stderr_terminal")
def test_show_live_status_keeps_event_loop_running_when_terminal_stalls() -> None:
    async def run() -> None:
        output = _StalledTerminal()
        output.is_flowing.set()
        done = asyncio.Event()
        count = 0

        def create_status() -> Text:
            nonlocal count
            count += 1
            return Text(f"count {count}")

        task = asyncio.create_task(
            show_live_status(_create_console(output), create_status, done, interval=0.01)
        )
        await _wait_for_text(output, "count 1")
        output.is_flowing.clear()
        try:
            assert await asyncio.to_thread(output.has_blocked.wait, 5)
            start = asyncio.get_running_loop().time()
            logger.info("logged while stalled")
            await asyncio.sleep(0.05)
            assert asyncio.get_running_loop().time() - start < 5
        finally:
            output.is_flowing.set()
        await _wait_for_text(output, "logged while stalled")
        done.set()
        await task

    asyncio.run(run())


def test_log_through_restores_handlers(stderr_terminal: io.StringIO) -> None:
    output = io.StringIO()
    handlers = set(logging.getLogger("pymcap_cli").handlers)
    with log_setup.log_through(_create_console(output)):
        logger.info("inside")
    logger.info("outside")
    assert "inside" in output.getvalue()
    assert "outside" not in output.getvalue()
    assert "outside" in stderr_terminal.getvalue()
    assert set(logging.getLogger("pymcap_cli").handlers) == handlers


def test_log_through_keeps_logs_on_stderr_without_a_terminal(
    stderr_terminal: io.StringIO,
) -> None:
    output = io.StringIO()
    with log_setup.log_through(_create_console(output, is_terminal=False)):
        logger.info("inside")
    assert output.getvalue() == ""
    assert "inside" in stderr_terminal.getvalue()


@pytest.mark.usefixtures("stderr_terminal")
@pytest.mark.parametrize("logger_name", ["pymcap_cli.cmd", "robo_ws_bridge.client"])
def test_show_live_status_keeps_event_loop_running_when_a_log_line_stalls(
    monkeypatch: pytest.MonkeyPatch, logger_name: str
) -> None:
    # pytest's own handlers would hide that library warnings have none.
    monkeypatch.setattr(logging.getLogger(), "handlers", [])

    async def run() -> None:
        output = _StalledTerminal()
        output.is_flowing.set()
        done = asyncio.Event()
        task = asyncio.create_task(
            show_live_status(_create_console(output), lambda: Text("same"), done, interval=0.01)
        )
        await _wait_for_text(output, "same")
        output.is_flowing.clear()
        # Releases the terminal even when the event loop is blocked.
        release = threading.Timer(2, output.is_flowing.set)
        release.start()
        logging.getLogger(logger_name).warning("logged while stalled")
        try:
            assert await asyncio.to_thread(output.has_blocked.wait, 5)
            await asyncio.sleep(0.1)
            assert not output.is_flowing.is_set()
        finally:
            release.cancel()
            output.is_flowing.set()
        await _wait_for_text(output, "logged while stalled")
        done.set()
        await task

    asyncio.run(run())


def test_log_through_survives_invalid_markup(stderr_terminal: io.StringIO) -> None:
    output = io.StringIO()
    with log_setup.log_through(_create_console(output)):
        logger.warning("failed: [/CAM_FRONT/image]")
        logger.warning("still logging")
    assert "failed: [/CAM_FRONT/image]" in output.getvalue()
    assert "still logging" in output.getvalue()
    assert stderr_terminal.getvalue() == ""
