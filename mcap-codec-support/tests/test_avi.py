"""Tests for the AVI framing used on pipes to and from ffmpeg."""

import subprocess

import pytest
from mcap_codec_support.video.avi import AVIParser, avi_frame, avi_stream_header
from mcap_codec_support.video.common import PROBE_JPEG
from mcap_codec_support.video.ffmpeg import find_ffmpeg


def test_avi_frame_pads_odd_sizes() -> None:
    assert avi_frame(b"abc") == b"00dc\x03\x00\x00\x00abc\x00"
    assert avi_frame(b"abcd") == b"00dc\x04\x00\x00\x00abcd"


def test_avi_parser_returns_each_frame_as_soon_as_it_is_complete() -> None:
    parser = AVIParser()

    assert parser.feed(avi_stream_header(b"MJPG", 32, 32)) == []
    assert parser.feed(avi_frame(b"abc")[:-1]) == []
    assert parser.feed(b"\x00") == [b"abc"]
    assert parser.feed(avi_frame(b"de") + avi_frame(b"f")) == [b"de", b"f"]
    assert parser.flush_list() == []


def test_avi_parser_accepts_any_split() -> None:
    stream = avi_stream_header(b"H264", 640, 480) + avi_frame(b"abc") + avi_frame(b"RIFFLIST")
    parser = AVIParser()

    frames = [frame for byte in stream for frame in parser.feed(bytes([byte]))]

    assert frames == [b"abc", b"RIFFLIST"]


def test_avi_parser_skips_other_chunks_and_timestamp_gaps() -> None:
    index = b"idx1\x04\x00\x00\x00abcd"
    parser = AVIParser()

    assert parser.feed(avi_frame(b"") + index + avi_frame(b"abc")) == [b"abc"]


@pytest.mark.skipif(find_ffmpeg() is None, reason="ffmpeg not available")
def test_ffmpeg_copies_an_avi_stream_unchanged() -> None:
    ffmpeg = find_ffmpeg()
    assert ffmpeg is not None
    frames = [PROBE_JPEG, PROBE_JPEG + b"tail", PROBE_JPEG]
    stream = avi_stream_header(b"MJPG", 32, 32) + b"".join(map(avi_frame, frames))

    result = subprocess.run(
        [ffmpeg, "-v", "error", "-f", "avi", "-i", "-", "-c", "copy", "-f", "avi", "-"],
        input=stream,
        capture_output=True,
        check=True,
    )

    assert AVIParser().feed(result.stdout) == frames
