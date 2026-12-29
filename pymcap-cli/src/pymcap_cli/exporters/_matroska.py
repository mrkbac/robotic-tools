"""Minimal Matroska framing to pipe raw video with real timestamps into ffmpeg.

``rawvideo`` input carries no timestamps, so ffmpeg would space frames evenly and
lose the recorded timing.
"""

from __future__ import annotations

# EBML writes a size in 1 to 8 bytes; always using 8 keeps this simple.
_SIZE_MARKER = 1 << 56
_UNKNOWN_SIZE = b"\x01" + b"\xff" * 7

_EBML = b"\x1a\x45\xdf\xa3"
_EBML_VERSION = b"\x42\x86"
_EBML_READ_VERSION = b"\x42\xf7"
_EBML_MAX_ID_LENGTH = b"\x42\xf2"
_EBML_MAX_SIZE_LENGTH = b"\x42\xf3"
_DOC_TYPE = b"\x42\x82"
_DOC_TYPE_VERSION = b"\x42\x87"
_DOC_TYPE_READ_VERSION = b"\x42\x85"
_SEGMENT = b"\x18\x53\x80\x67"
_INFO = b"\x15\x49\xa9\x66"
_TIMESTAMP_SCALE = b"\x2a\xd7\xb1"
_MUXING_APP = b"\x4d\x80"
_WRITING_APP = b"\x57\x41"
_TRACKS = b"\x16\x54\xae\x6b"
_TRACK_ENTRY = b"\xae"
_TRACK_NUMBER = b"\xd7"
_TRACK_UID = b"\x73\xc5"
_TRACK_TYPE = b"\x83"
_FLAG_LACING = b"\x9c"
_CODEC_ID = b"\x86"
_VIDEO = b"\xe0"
_PIXEL_WIDTH = b"\xb0"
_PIXEL_HEIGHT = b"\xba"
_UNCOMPRESSED_FOURCC = b"\x2e\xb5\x24"
_CLUSTER = b"\x1f\x43\xb6\x75"
_CLUSTER_TIMESTAMP = b"\xe7"
_SIMPLE_BLOCK = b"\xa3"

_VIDEO_TRACK_TYPE = 1
_NANOSECONDS_PER_MICROSECOND = 1000
# Track 1, zero offset from the cluster timestamp, keyframe.
_BLOCK_HEADER = b"\x81\x00\x00\x80"

# ffmpeg pixel format -> FourCC of its uncompressed video.
PIX_FMT_FOURCC: dict[str, bytes] = {
    "rgb24": b"RGB\x18",
    "bgr24": b"BGR\x18",
    "gray": b"Y800",
}


def _size(value: int) -> bytes:
    return (value | _SIZE_MARKER).to_bytes(8, "big")


def _element(element_id: bytes, payload: bytes) -> bytes:
    return element_id + _size(len(payload)) + payload


def _unsigned(element_id: bytes, value: int) -> bytes:
    return _element(element_id, value.to_bytes(8, "big"))


def matroska_header(pix_fmt: str, width: int, height: int) -> bytes:
    """Open a stream with one uncompressed video track and microsecond timestamps."""
    ebml = (
        _unsigned(_EBML_VERSION, 1)
        + _unsigned(_EBML_READ_VERSION, 1)
        + _unsigned(_EBML_MAX_ID_LENGTH, 4)
        + _unsigned(_EBML_MAX_SIZE_LENGTH, 8)
        + _element(_DOC_TYPE, b"matroska")
        + _unsigned(_DOC_TYPE_VERSION, 4)
        + _unsigned(_DOC_TYPE_READ_VERSION, 2)
    )
    info = (
        _unsigned(_TIMESTAMP_SCALE, _NANOSECONDS_PER_MICROSECOND)
        + _element(_MUXING_APP, b"pymcap-cli")
        + _element(_WRITING_APP, b"pymcap-cli")
    )
    video = (
        _unsigned(_PIXEL_WIDTH, width)
        + _unsigned(_PIXEL_HEIGHT, height)
        + _element(_UNCOMPRESSED_FOURCC, PIX_FMT_FOURCC[pix_fmt])
    )
    track = (
        _unsigned(_TRACK_NUMBER, 1)
        + _unsigned(_TRACK_UID, 1)
        + _unsigned(_TRACK_TYPE, _VIDEO_TRACK_TYPE)
        + _unsigned(_FLAG_LACING, 0)
        + _element(_CODEC_ID, b"V_UNCOMPRESSED")
        + _element(_VIDEO, video)
    )
    return (
        _element(_EBML, ebml)
        + (_SEGMENT + _UNKNOWN_SIZE)
        + _element(_INFO, info)
        + _element(_TRACKS, _element(_TRACK_ENTRY, track))
    )


def matroska_frame_header(size: int, timestamp_us: int) -> bytes:
    """Return the bytes that precede one frame of *size* bytes, in its own cluster."""
    block = _SIMPLE_BLOCK + _size(len(_BLOCK_HEADER) + size) + _BLOCK_HEADER
    timestamp = _unsigned(_CLUSTER_TIMESTAMP, timestamp_us)
    return _CLUSTER + _size(len(timestamp) + len(block) + size) + timestamp + block
