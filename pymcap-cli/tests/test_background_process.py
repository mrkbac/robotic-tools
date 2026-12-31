"""Tests for processes that stay out of the way."""

from __future__ import annotations

import os
import subprocess
import sys
import time

import pytest
from pymcap_cli.core.background_process import default_background_cores


def test_default_background_cores_is_at_least_one() -> None:
    assert 1 <= default_background_cores() <= (os.cpu_count() or 1)


_CHILD = """
import multiprocessing, os, sys, time
from pymcap_cli.core.background_process import enter_background

def work(sender):
    enter_background(1)
    sender.send((os.getpid(), os.nice(0), len(os.sched_getaffinity(0))))
    time.sleep(60)

if __name__ == "__main__":
    receiver, sender = multiprocessing.get_context("spawn").Pipe(duplex=False)
    multiprocessing.get_context("spawn").Process(target=work, args=(sender,)).start()
    print(*receiver.recv(), flush=True)
    os._exit(0)  # like a crash: nothing stops the child
"""


@pytest.mark.skipif(sys.platform != "linux", reason="limits cores with a Linux call")
def test_enter_background_limits_the_process_and_ends_it_with_its_parent(tmp_path) -> None:
    script = tmp_path / "parent.py"
    script.write_text(_CHILD)

    result = subprocess.run(
        [sys.executable, str(script)], stdout=subprocess.PIPE, text=True, timeout=30, check=True
    )

    pid, nice, cores = (int(value) for value in result.stdout.split())
    assert (nice, cores) == (19, 1)
    deadline = time.monotonic() + 10
    while _is_running(pid) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not _is_running(pid)


def _is_running(pid: int) -> bool:
    try:
        with open(f"/proc/{pid}/stat") as stat:
            return stat.read().rpartition(")")[2].split()[0] != "Z"
    except FileNotFoundError:
        return False
