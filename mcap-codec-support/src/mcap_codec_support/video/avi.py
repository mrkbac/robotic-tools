"""Minimal AVI framing for frame-exact pipes to and from ffmpeg.

Raw H.264/H.265 and MJPEG streams carry no frame sizes, so a reader only knows a
frame has ended once the next one starts. AVI prefixes every frame with its size,
which removes that one-frame delay in both directions.
"""

from __future__ import annotations

import struct

_CHUNK_HEADER_LEN = 8
_LIST_HEADER_LEN = 12
_VIDEO_CHUNK = b"00dc"
# The stream length is unknown up front; readers of a pipe stop at end of file.
_OPEN_ENDED = 0x7FFFFFFF


def _chunk(tag: bytes, data: bytes) -> bytes:
    return b"".join((tag, struct.pack("<I", len(data)), data, b"\0" * (len(data) & 1)))


def avi_stream_header(fourcc: bytes, width: int, height: int, *, fps: int = 30) -> bytes:
    """Return the bytes that open a single-video-stream AVI of unknown length."""
    main_header = struct.pack(
        "<14I", 1_000_000 // fps, 0, 0, 0, 0, 0, 1, 0, width, height, 0, 0, 0, 0
    )
    stream_header = struct.pack(
        "<4s4sIHH8I4H",
        *(b"vids", fourcc, 0, 0, 0),
        *(0, 1, fps, 0, _OPEN_ENDED, 0, 0, 0),
        *(0, 0, 0, 0),
    )
    stream_format = struct.pack("<IiiHH4s5I", 40, width, height, 1, 24, fourcc, 0, 0, 0, 0, 0)
    stream_list = _chunk(b"strh", stream_header) + _chunk(b"strf", stream_format)
    headers = _chunk(b"avih", main_header) + _chunk(b"LIST", b"strl" + stream_list)
    open_ended = struct.pack("<I", _OPEN_ENDED)
    return b"".join(
        (
            *(b"RIFF", open_ended, b"AVI ", _chunk(b"LIST", b"hdrl" + headers)),
            *(b"LIST", open_ended, b"movi"),
        )
    )


def avi_frame(data: bytes) -> bytes:
    """Wrap one encoded frame for a stream opened with :func:`avi_stream_header`."""
    return _chunk(_VIDEO_CHUNK, data)


class AVIParser:
    """Split the output of ``ffmpeg -f avi`` into encoded frames."""

    def __init__(self) -> None:
        self._buf = bytearray()

    def feed(self, data: bytes) -> list[bytes]:
        self._buf.extend(data)
        frames: list[bytes] = []
        pos = 0
        while pos + _CHUNK_HEADER_LEN <= len(self._buf):
            tag = self._buf[pos : pos + 4]
            if tag in (b"RIFF", b"LIST"):
                # Descend: a pipe cannot seek back, so ffmpeg never fills in list sizes.
                if pos + _LIST_HEADER_LEN > len(self._buf):
                    break
                pos += _LIST_HEADER_LEN
                continue
            size = int.from_bytes(self._buf[pos + 4 : pos + 8], "little")
            start = pos + _CHUNK_HEADER_LEN
            end = start + size + (size & 1)
            if end > len(self._buf):
                break
            # ffmpeg writes empty chunks to fill timestamp gaps.
            if tag == _VIDEO_CHUNK and size:
                frames.append(bytes(self._buf[start : start + size]))
            pos = end
        del self._buf[:pos]
        return frames

    def flush_list(self) -> list[bytes]:
        """Return nothing: a complete chunk is always emitted by :meth:`feed`."""
        return []
