"""Strict JPEG checks and decoding.

Pillow and ffmpeg conceal damaged JPEG data; libjpeg-turbo reports it, and
simplejpeg turns those reports into errors.
"""

from __future__ import annotations

import re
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
# Scan data contains only stuffed 0xFF bytes and restart markers.
_NEXT_MARKER = re.compile(rb"\xff[^\x00\xd0-\xd7\xff]")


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
    tables: set[int] = set()
    has_supported_frame = has_scan = False
    offset = 2
    while offset + 4 <= len(data) and data[offset] == 0xFF:
        marker = data[offset + 1]
        if marker == 0xFF:
            offset += 1
            continue
        end = offset + 2 + int.from_bytes(data[offset + 2 : offset + 4], "big")
        segment = data[offset + 4 : end]
        if marker == _DHT:
            tables |= _defined_huffman_tables(segment)
        elif marker == _SOS:
            if not _used_huffman_tables(segment) <= tables:
                return False
            has_scan = True
            following = _NEXT_MARKER.search(data, end)
            if following is None:
                break
            end = following.start()
        has_supported_frame |= marker in _HUFFMAN_FRAMES
        offset = end
    return has_scan and has_supported_frame


# A table is named by its class (0 for DC, 1 for AC) in the high bits and its id.
def _defined_huffman_tables(segment: bytes) -> set[int]:
    tables = set()
    offset = 0
    while offset + 17 <= len(segment):
        tables.add(segment[offset])
        offset += 17 + sum(segment[offset + 1 : offset + 17])
    return tables


def _used_huffman_tables(segment: bytes) -> set[int]:
    component_count = segment[0]
    selectors = segment[2 : 2 + 2 * component_count : 2]
    first, last, approximation = segment[1 + 2 * component_count :][:3]
    tables = set()
    # Later progressive passes refine DC values with plain bits.
    if first == 0 and approximation >> 4 == 0:
        tables |= {selector >> 4 for selector in selectors}
    if last > 0:
        tables |= {0x10 | selector & 0x0F for selector in selectors}
    return tables
