from __future__ import annotations

import json
import subprocess
from typing import TYPE_CHECKING

import pytest
from mcap_codec_support.video.ffmpeg import check_encoder_cli, find_ffmpeg, find_ffprobe
from mcap_codec_support.video.sps import (
    h264_sps_to_reorder_frames,
    h265_sps_to_reorder_frames,
    is_h264_b_slice,
)

if TYPE_CHECKING:
    from pathlib import Path


def _u(value: int, count: int) -> str:
    return format(value, f"0{count}b")


def _golomb(*values: int) -> str:
    codes = (format(value + 1, "b") for value in values)
    return "".join("0" * (len(code) - 1) + code for code in codes)


def _nal(*bits: str) -> bytes:
    joined = "".join(bits) + "1"
    joined += "0" * (-len(joined) % 8)
    data = int(joined, 2).to_bytes(len(joined) // 8, "big")
    escaped = bytearray()
    for byte in data:
        if escaped[-2:] == b"\0\0" and byte <= 3:
            escaped.append(3)
        escaped.append(byte)
    return bytes(escaped)


def _h264_header(profile: int) -> str:
    return _u(0x67, 8) + _u(profile, 8) + _u(0, 8) + _u(40, 8) + _golomb(0)


# log2_max_frame_num, POC type 0, four reference frames, 640x480, progressive, uncropped.
_H264_FRAME = _golomb(0, 0, 0) + _golomb(4) + "0" + _golomb(39, 29) + "1" + "1" + "0"
_H264_RESTRICTION = "1" + "1" + _golomb(0, 0, 10, 10) + _golomb(3) + _golomb(4)
_H265_LEVEL = _u(120, 8)
_H265_PROFILE = _u(1, 88)


def test_h264_sps_to_reorder_frames_without_usability_information() -> None:
    assert h264_sps_to_reorder_frames(_nal(_h264_header(66), _H264_FRAME, "0")) is None


def test_h264_sps_to_reorder_frames_without_restriction() -> None:
    vui = "1" + "0" * 9
    assert h264_sps_to_reorder_frames(_nal(_h264_header(77), _H264_FRAME, vui)) is None


def test_h264_sps_to_reorder_frames_reads_every_optional_field() -> None:
    scaling_lists = "1" + "1" + _golomb(16) + ("1" + "1" * 16) + "0" * 10
    high = _golomb(3) + "0" + _golomb(0, 0) + "0" + scaling_lists
    frame = (
        _golomb(0) + _golomb(1) + "0" + _golomb(1, 2) + _golomb(2) + _golomb(3, 4)  # POC type 1
        + _golomb(4) + "0" + _golomb(39, 14) + "0" + "1" + "1"  # interlaced
        + "1" + _golomb(0, 0, 0, 4)
    )  # fmt: skip
    hrd = _golomb(0) + _u(0, 8) + _golomb(100, 200) + "1" + _u(0, 20)
    vui = (
        "1" + "1" + _u(255, 8) + _u(1, 16) + _u(1, 16)
        + "1" + "0"
        + "1" + _u(5, 3) + "0" + "1" + _u(1, 8) * 3
        + "1" + _golomb(0, 0)
        + "1" + _u(1, 32) + _u(60, 32) + "1"
        + "1" + hrd + "1" + hrd + "0"
        + "0"
    )  # fmt: skip

    sps = _nal(_h264_header(244), high, frame, vui, _H264_RESTRICTION)

    assert h264_sps_to_reorder_frames(sps) == 3


@pytest.mark.parametrize(
    ("slice_type", "expected"), [(0, False), (1, True), (2, False), (5, False), (6, True)]
)
def test_is_h264_b_slice(slice_type: int, expected: bool) -> None:
    assert is_h264_b_slice(_nal(_u(0x01, 8), _golomb(0, slice_type))) is expected


def test_is_h264_b_slice_of_a_truncated_slice() -> None:
    assert not is_h264_b_slice(b"\x01")


@pytest.mark.parametrize("has_layer_info", [True, False])
def test_h265_sps_to_reorder_frames_reads_the_highest_layer(has_layer_info: bool) -> None:
    layers = _golomb(1, 0, 0) + _golomb(4, 2, 0) if has_layer_info else _golomb(4, 2, 0)
    sps = _nal(
        _u(0x4201, 16), _u(0, 4), _u(1, 3), "1",
        _H265_PROFILE, _H265_LEVEL,
        "11", "0" * 14, _H265_PROFILE, _H265_LEVEL,
        _golomb(0), _golomb(3), "0", _golomb(640, 480),
        "1", _golomb(0, 0, 0, 4),
        _golomb(0, 0, 4), "1" if has_layer_info else "0", layers,
    )  # fmt: skip

    assert h265_sps_to_reorder_frames(sps) == 2


def test_h264_sps_to_reorder_frames_rejects_a_truncated_unit() -> None:
    with pytest.raises(ValueError, match="truncated"):
        h264_sps_to_reorder_frames(b"\x67\x64\0\x28")


def test_h264_sps_to_reorder_frames_rejects_an_overlong_code() -> None:
    with pytest.raises(ValueError, match="too long"):
        h264_sps_to_reorder_frames(b"\x67\x64\0\x28" + bytes(1_000_000) + b"\x80")


@pytest.mark.skipif(find_ffmpeg() is None, reason="ffmpeg not available")
@pytest.mark.parametrize(
    ("encoder", "options"),
    [
        ("libx264", ["-bf", "0"]),
        ("libx264", ["-bf", "1"]),
        ("libx264", ["-bf", "3"]),
        ("libx264", ["-bf", "3", "-pix_fmt", "yuv444p", "-x264-params", "nal-hrd=vbr"]),
        ("libx265", ["-x265-params", "bframes=0"]),
        ("libx265", ["-x265-params", "bframes=4:temporal-layers=1"]),
    ],
)
def test_sps_to_reorder_frames_matches_ffprobe(
    tmp_path: Path, encoder: str, options: list[str]
) -> None:
    ffmpeg, ffprobe = find_ffmpeg(), find_ffprobe()
    assert ffmpeg is not None
    assert ffprobe is not None
    if not check_encoder_cli(encoder):
        pytest.skip(f"{encoder} not available")
    codec = "h264" if encoder == "libx264" else "hevc"
    stream = tmp_path / f"stream.{codec}"
    subprocess.run(
        [
            *(ffmpeg, "-loglevel", "error", "-f", "lavfi", "-i", "testsrc2=s=128x96:d=1"),
            *("-c:v", encoder, "-b:v", "200k", "-maxrate", "200k", "-bufsize", "400k"),
            *options,
            *("-f", codec, str(stream)),
        ],
        check=True,
    )
    probe = subprocess.run(
        [ffprobe, "-loglevel", "error", "-show_streams", "-of", "json", str(stream)],
        check=True,
        capture_output=True,
    )
    expected = json.loads(probe.stdout)["streams"][0]["has_b_frames"]
    data = stream.read_bytes()
    nal_header = b"\0\0\1\x67" if codec == "h264" else b"\0\0\1\x42\x01"
    start = data.index(nal_header) + 3
    sps = data[start : data.index(b"\0\0\1", start)].rstrip(b"\0")

    reorder = h264_sps_to_reorder_frames if codec == "h264" else h265_sps_to_reorder_frames
    assert reorder(sps) == expected
