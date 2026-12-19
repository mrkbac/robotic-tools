"""Pytest configuration for mcap-codec-support."""

import os

from mcap_codec_support.video.ffmpeg import find_ffmpeg


def pytest_configure() -> None:
    # portable-ffmpeg locks its download per process only, so xdist workers that
    # collect at once race to publish the binaries. Fetch them before they start.
    if os.environ.get("PYTEST_XDIST_WORKER") is None:
        find_ffmpeg()
