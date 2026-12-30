"""Tests for turning camera messages into pictures."""

from __future__ import annotations

import io
import subprocess

import pytest
from PIL import Image
from pymcap_cli.core.sensor_decoder import CompressedImage, RawImage, VideoPacket
from pymcap_cli.exporters import frame_image
from pymcap_cli.exporters.frame_image import decode_camera_image, has_video_support


def _keyframe(codec: str, container: str) -> bytes:
    return subprocess.run(
        [
            *("ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=blue:s=160x96"),
            *("-frames:v", "1", "-c:v", codec, "-f", container, "-"),
        ],
        check=True,
        capture_output=True,
    ).stdout


def test_decode_camera_image_compressed_png() -> None:
    buffer = io.BytesIO()
    Image.new("RGB", (3, 2), (1, 2, 3)).save(buffer, format="PNG")

    image = decode_camera_image(CompressedImage(buffer.getvalue(), "png"))

    assert image.size == (3, 2)
    assert image.convert("RGB").getpixel((0, 0)) == (1, 2, 3)


def test_decode_camera_image_raw_bgr_with_row_padding() -> None:
    raw = RawImage(width=1, height=2, encoding="bgr8", step=4, data=b"\x03\x02\x01\x00" * 2)

    image = decode_camera_image(raw)

    assert image.size == (1, 2)
    assert image.convert("RGB").getpixel((0, 1)) == (1, 2, 3)


@pytest.mark.parametrize(
    ("codec", "container", "video_format"),
    [("libx264", "h264", "h264"), ("libx265", "hevc", "h265")],
)
def test_decode_camera_image_single_video_keyframe(
    codec: str, container: str, video_format: str
) -> None:
    image = decode_camera_image(VideoPacket(_keyframe(codec, container), video_format))

    assert image.size == (160, 96)
    assert image.convert("RGB").getpixel((80, 48)) == pytest.approx((0, 0, 254), abs=6)


@pytest.mark.parametrize(
    "message",
    [
        CompressedImage(b"not an image", "jpeg"),
        RawImage(width=2, height=2, encoding="rgb8", step=6, data=b"short"),
        RawImage(width=1, height=1, encoding="unknown", step=1, data=b"a"),
        RawImage(width=0, height=1, encoding="rgb8", step=0, data=b"abc"),
        RawImage(width=2**31, height=1, encoding="rgb8", step=0, data=b"abc"),
        RawImage(width=200_000, height=200_000, encoding="rgb8", step=0, data=b"abc"),
        VideoPacket(b"\x00\x00\x00\x01\x65\x88", "h264"),
        VideoPacket(b"\x00", "unknown"),
    ],
)
def test_decode_camera_image_damaged_or_unsupported_raises(
    message: CompressedImage | RawImage | VideoPacket,
) -> None:
    with pytest.raises((OSError, ValueError)):
        decode_camera_image(message)


@pytest.mark.parametrize(
    ("modules", "ffmpeg", "expected"),
    [
        ({"mcap_codec_support"}, "/usr/bin/ffmpeg", True),
        ({"mcap_codec_support", "portable_ffmpeg"}, None, True),
        ({"mcap_codec_support"}, None, False),
        (set(), "/usr/bin/ffmpeg", False),
    ],
)
def test_has_video_support(
    monkeypatch: pytest.MonkeyPatch, modules: set[str], ffmpeg: str | None, expected: bool
) -> None:
    monkeypatch.setattr(
        frame_image.importlib.util, "find_spec", lambda name: name if name in modules else None
    )
    monkeypatch.setattr(frame_image.shutil, "which", lambda _name: ffmpeg)

    assert has_video_support() is expected
