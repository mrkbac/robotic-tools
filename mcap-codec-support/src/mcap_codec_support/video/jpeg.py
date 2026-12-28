"""Strict JPEG checks and decoding.

Pillow and ffmpeg conceal damaged JPEG data; libjpeg-turbo reports it, and
simplejpeg turns those reports into errors.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from mcap_codec_support.video.common import (
    CorruptImageError,
    VideoEncoderError,
    validate_jpeg_boundaries,
)

if TYPE_CHECKING:
    import numpy as np

_EOI = b"\xff\xd9"
_SOS = 0xDA
_DHT = 0xC4
# Baseline, extended and progressive Huffman-coded frames.
_HUFFMAN_FRAMES = frozenset({0xC0, 0xC1, 0xC2})


def _decode_strict(
    data: bytes, colorspace: Literal["RGB", "Gray"], *, is_downscaled: bool = False
) -> np.ndarray:
    try:
        import simplejpeg  # noqa: PLC0415
    except ImportError as exc:
        raise VideoEncoderError(
            "simplejpeg is required to check JPEG images. "
            "Install with: uv add 'mcap-codec-support[video]'"
        ) from exc

    def decode(jpeg: bytes) -> np.ndarray:
        # The smallest size libjpeg-turbo offers is an eighth; 0 means full size.
        min_size = 1 if is_downscaled else 0
        return simplejpeg.decode_jpeg(
            jpeg, colorspace=colorspace, min_height=min_size, min_width=min_size
        )

    validate_jpeg_boundaries(data, "jpeg")
    try:
        return decode(data)
    except ValueError as exc:
        # Some cameras pad the end of the scan with zeros, which is harmless.
        unpadded = data[: -len(_EOI)].rstrip(b"\0")
        if len(unpadded) < len(data) - len(_EOI):
            stuffing = b"\0" if unpadded.endswith(b"\xff") else b""
            try:
                return decode(unpadded + stuffing + _EOI)
            except ValueError:
                pass
        raise CorruptImageError(f"Failed to decode compressed image: {exc}") from exc


def validate_jpeg(data: bytes) -> tuple[int, int]:
    """Return ``(width, height)`` of a JPEG; raise ``CorruptImageError`` if it is damaged.

    Reads every coded value but reconstructs an eighth of the resolution, which
    costs about half as much as a full decode.
    """
    _decode_strict(data, "Gray", is_downscaled=True)
    import simplejpeg  # noqa: PLC0415

    height, width, _colorspace, _subsampling = simplejpeg.decode_jpeg_header(data)
    return width, height


def decode_jpeg_to_rgb24(data: bytes) -> tuple[bytes, int, int]:
    """Decode a JPEG to ``(rgb24 bytes, width, height)`` without concealing damage."""
    pixels = _decode_strict(data, "RGB")
    height, width, _channels = pixels.shape
    return pixels.tobytes(), width, height


def is_self_contained_jpeg(data: bytes) -> bool:
    """Whether ffmpeg decodes this JPEG the same way regardless of the images before it.

    ffmpeg's decoder keeps Huffman tables between frames, so a JPEG that omits
    them would use those of the previous image. It also lacks arithmetic coding.
    """
    has_huffman_tables = has_supported_frame = False
    offset = 2
    while offset + 4 <= len(data) and data[offset] == 0xFF:
        marker = data[offset + 1]
        if marker == 0xFF:
            offset += 1
            continue
        if marker == _SOS:
            break
        has_huffman_tables |= marker == _DHT
        has_supported_frame |= marker in _HUFFMAN_FRAMES
        offset += 2 + int.from_bytes(data[offset + 2 : offset + 4], "big")
    return has_huffman_tables and has_supported_frame
