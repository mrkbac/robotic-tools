"""Tests for strict JPEG checks."""

import sys
from io import BytesIO

import pytest
from mcap_codec_support.video.common import CorruptImageError, VideoEncoderError
from mcap_codec_support.video.jpeg import (
    decode_jpeg_to_rgb24,
    is_self_contained_jpeg,
    validate_jpeg,
)
from PIL import Image

_PIXELS = bytes((x * 13 + y * 7) % 256 for y in range(49) for x in range(65 * 3))


def _jpeg(mode: str = "RGB", *, progressive: bool = False) -> bytes:
    buffer = BytesIO()
    image = Image.frombytes("RGB", (65, 49), _PIXELS).convert(mode)
    image.save(buffer, format="JPEG", progressive=progressive)
    return buffer.getvalue()


def _without_segments(jpeg: bytes, marker: int) -> bytes:
    parts = [jpeg[:2]]
    offset = 2
    while jpeg[offset + 1] != 0xDA:
        end = offset + 2 + int.from_bytes(jpeg[offset + 2 : offset + 4], "big")
        if jpeg[offset + 1] != marker:
            parts.append(jpeg[offset:end])
        offset = end
    return b"".join(parts) + jpeg[offset:]


@pytest.mark.parametrize("mode", ["L", "RGB", "CMYK"])
@pytest.mark.parametrize("progressive", [False, True])
def test_validate_jpeg_accepts_valid_images(mode: str, progressive: bool) -> None:
    jpeg = _jpeg(mode, progressive=progressive)

    assert validate_jpeg(jpeg) == (65, 49)
    pixels, width, height = decode_jpeg_to_rgb24(jpeg)
    assert (len(pixels), width, height) == (65 * 49 * 3, 65, 49)


def test_decode_jpeg_to_rgb24_matches_pillow() -> None:
    jpeg = _jpeg()

    assert decode_jpeg_to_rgb24(jpeg)[0] == Image.open(BytesIO(jpeg)).tobytes()


@pytest.mark.parametrize("progressive", [False, True])
def test_validate_jpeg_rejects_truncated_scan(progressive: bool) -> None:
    jpeg = _jpeg(progressive=progressive)
    truncated = jpeg[: len(jpeg) * 3 // 4] + b"\xff\xd9"

    with pytest.raises(CorruptImageError, match="Failed to decode compressed image"):
        validate_jpeg(truncated)
    with pytest.raises(CorruptImageError):
        decode_jpeg_to_rgb24(truncated)
    # A damaged image leaves nothing behind for the next one.
    assert validate_jpeg(jpeg) == (65, 49)


def test_validate_jpeg_rejects_missing_end_marker() -> None:
    with pytest.raises(CorruptImageError, match="start or end marker"):
        validate_jpeg(_jpeg()[:-2])


def test_validate_jpeg_rejects_missing_quantization_tables() -> None:
    with pytest.raises(CorruptImageError, match="Quantization table"):
        validate_jpeg(_without_segments(_jpeg(), 0xDB))


@pytest.mark.parametrize("padding", [1, 7])
def test_validate_jpeg_accepts_zero_padding_before_the_end(padding: int) -> None:
    jpeg = _jpeg()

    padded = jpeg[:-2] + bytes(padding) + jpeg[-2:]

    assert validate_jpeg(padded) == (65, 49)
    assert decode_jpeg_to_rgb24(padded) == decode_jpeg_to_rgb24(jpeg)


def test_validate_jpeg_rejects_zero_padding_after_a_truncated_scan() -> None:
    jpeg = _jpeg()

    with pytest.raises(CorruptImageError):
        validate_jpeg(jpeg[: len(jpeg) * 3 // 4] + bytes(8) + b"\xff\xd9")


def test_validate_jpeg_reports_missing_simplejpeg(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "simplejpeg", None)

    with pytest.raises(VideoEncoderError, match="simplejpeg is required") as error:
        validate_jpeg(_jpeg())

    assert not isinstance(error.value, CorruptImageError)


def test_is_self_contained_jpeg_requires_huffman_tables() -> None:
    jpeg = _jpeg()

    assert is_self_contained_jpeg(jpeg)
    assert is_self_contained_jpeg(_jpeg(progressive=True))
    assert is_self_contained_jpeg(jpeg[:2] + b"\xff" + jpeg[2:])
    assert not is_self_contained_jpeg(_without_segments(jpeg, 0xC4))


@pytest.mark.parametrize("table", [0x00, 0x10, 0x01, 0x11])
@pytest.mark.parametrize("is_progressive", [False, True])
def test_is_self_contained_jpeg_requires_each_table(table: int, is_progressive: bool) -> None:
    jpeg = _jpeg(progressive=is_progressive)
    offset = 0
    while (offset := jpeg.find(b"\xff\xc4", offset)) != -1:
        end = offset + 2 + int.from_bytes(jpeg[offset + 2 : offset + 4], "big")
        if jpeg[offset + 4] == table:
            jpeg = jpeg[:offset] + jpeg[end:]
        else:
            offset = end

    assert not is_self_contained_jpeg(jpeg)


def test_is_self_contained_jpeg_accepts_tables_in_one_segment() -> None:
    jpeg = _jpeg()
    tables = b""
    offset = 0
    while (offset := jpeg.find(b"\xff\xc4", offset)) != -1:
        end = offset + 2 + int.from_bytes(jpeg[offset + 2 : offset + 4], "big")
        tables += jpeg[offset + 4 : end]
        jpeg = jpeg[:offset] + jpeg[end:]
    segment = b"\xff\xc4" + (len(tables) + 2).to_bytes(2, "big") + tables

    assert is_self_contained_jpeg(jpeg[:2] + segment + jpeg[2:])


def test_is_self_contained_jpeg_without_an_end_marker() -> None:
    assert is_self_contained_jpeg(_jpeg()[:-2])


def test_is_self_contained_jpeg_rejects_arithmetic_coding() -> None:
    assert not is_self_contained_jpeg(_jpeg().replace(b"\xff\xc0", b"\xff\xc9"))
