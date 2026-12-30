"""FFmpeg subprocess-based video compression and decompression backend.

All ``ffmpeg`` / ``ffprobe`` subprocess usage is confined to this module. Uses the
system binaries, or portable-ffmpeg when none are installed.
"""

from __future__ import annotations

import contextlib
import logging
import os
import platform
import re
import shutil
import struct
import subprocess
import threading
from collections import deque
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from queue import Empty, Queue
from typing import TYPE_CHECKING, TypeVar

from mcap_codec_support.video.avi import AVIParser, avi_frame, avi_stream_header
from mcap_codec_support.video.common import (
    HW_PROBE_JPEG,
    DecompressedFrame,
    EncoderConfig,
    VideoEncoderError,
    build_encoder_options,
)
from mcap_codec_support.video.common import (
    resolve_encoder as _resolve_encoder,
)
from mcap_codec_support.video.sps import (
    h264_sps_to_reorder_frames,
    h265_sps_to_reorder_frames,
    is_h264_b_slice,
)

if TYPE_CHECKING:
    from collections.abc import Iterator
    from typing import IO

logger = logging.getLogger(__name__)

_T = TypeVar("_T")

# Start decoding with the first frame instead of probing several.
_NO_PROBE_ARGS = ("-probesize", "32", "-analyzeduration", "0")
_AVI_INPUT_ARGS = (*_NO_PROBE_ARGS, "-f", "avi")

# ---------------------------------------------------------------------------
# ffmpeg discovery
# ---------------------------------------------------------------------------


FFMPEG_MISSING = (
    "ffmpeg not found on PATH. Install ffmpeg, or get a bundled one with: "
    "uv add 'mcap-codec-support[video]'"
)


def find_ffmpeg() -> str | None:
    """Prefer system FFmpeg, downloading portable binaries only when missing."""
    if path := shutil.which("ffmpeg"):
        return path
    paths = _portable_binaries()
    return str(paths[0]) if paths is not None else None


def find_ffprobe() -> str | None:
    """Prefer system ffprobe, falling back to the portable binary."""
    if path := shutil.which("ffprobe"):
        return path
    paths = _portable_binaries()
    return str(paths[1]) if paths is not None else None


def _portable_binaries() -> tuple[Path, Path] | None:
    try:
        from portable_ffmpeg import get_ffmpeg  # noqa: PLC0415
    except ImportError:
        return None
    try:
        return get_ffmpeg()
    except Exception as exc:
        raise VideoEncoderError(f"Could not obtain portable FFmpeg: {exc}") from exc


def check_encoder_cli(encoder_name: str) -> bool:
    """Check whether the system ``ffmpeg`` supports *encoder_name*."""
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        return False
    try:
        result = subprocess.run(  # noqa: S603
            [ffmpeg, "-hide_banner", "-encoders"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        for line in result.stdout.splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[1] == encoder_name:
                return True
    except (subprocess.TimeoutExpired, OSError):
        pass
    return False


@lru_cache(maxsize=32)
def probe_encoder_cli(encoder_name: str, timeout: float = 5.0) -> bool:
    """Check that *encoder_name* can encode a frame on this host.

    FFmpeg may list hardware encoders compiled into the binary even when the
    corresponding device or driver is unavailable. A small real encode keeps
    automatic selection from choosing those unusable encoders.
    """
    ffmpeg = find_ffmpeg()
    if not ffmpeg or not check_encoder_cli(encoder_name):
        return False
    width = height = 256
    try:
        result = subprocess.run(  # noqa: S603
            [
                ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "yuv420p",
                "-s:v",
                f"{width}x{height}",
                "-r",
                "1",
                "-i",
                "pipe:0",
                "-frames:v",
                "1",
                "-c:v",
                encoder_name,
                "-f",
                "null",
                "-",
            ],
            input=bytes(width * height * 3 // 2),
            capture_output=True,
            timeout=timeout,
            check=False,
        )
    except (subprocess.TimeoutExpired, OSError):
        return False
    return result.returncode == 0


def resolve_encoder(codec: str) -> str:
    """Pick the best working encoder for *codec* using ffmpeg CLI to probe."""
    if not find_ffmpeg():
        raise VideoEncoderError(FFMPEG_MISSING)
    try:
        return _resolve_encoder(codec, test_fn=probe_encoder_cli)
    except ValueError as exc:
        raise VideoEncoderError(str(exc)) from exc


# ---------------------------------------------------------------------------
# Hardware MJPEG decode probe (portable JPEG-decode offload)
# ---------------------------------------------------------------------------

# Platform → hardware MJPEG decoders to try, best first. These offload JPEG
# decode off the CPU inside the same ffmpeg process that encodes. Apple's
# VideoToolbox exposes no named MJPEG *decoder* through ffmpeg (H.264/HEVC/ProRes
# only), so macOS has no candidate here and stays on CPU decode.
_HW_MJPEG_DECODERS: dict[str, tuple[str, ...]] = {
    "Linux": ("mjpeg_cuvid", "mjpeg_vaapi", "mjpeg_qsv"),
}


def _hw_mjpeg_candidates() -> tuple[str, ...]:
    """Hardware MJPEG decoders worth probing on this host, best first.

    On Jetson/Tegra ``mjpeg_cuvid`` (the CUDA NVDEC path) *hangs*, and the
    hardware JPEG path there is ``nvjpegdec`` via the ``gstreamer`` backend — so
    it is dropped to avoid paying the probe-timeout to rediscover that every run.
    """
    names = _HW_MJPEG_DECODERS.get(platform.system(), ())
    if Path("/etc/nv_tegra_release").exists():
        names = tuple(n for n in names if n != "mjpeg_cuvid")
    return names


def check_decoder_cli(decoder_name: str) -> bool:
    """Check whether the system ``ffmpeg`` lists *decoder_name*."""
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        return False
    try:
        result = subprocess.run(  # noqa: S603
            [ffmpeg, "-hide_banner", "-decoders"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (subprocess.TimeoutExpired, OSError):
        return False
    return any(
        len(parts) >= 2 and parts[1] == decoder_name
        for parts in (line.split() for line in result.stdout.splitlines())
    )


@lru_cache(maxsize=8)
def probe_hw_mjpeg_decoder(timeout: float = 2.5) -> str | None:
    """Return a *working* hardware MJPEG decoder name for this host, or None.

    Probes each platform candidate by actually decoding a tiny embedded JPEG
    under a hard *timeout*. A broken hardware decoder tends to *hang* rather than
    error (``mjpeg_cuvid`` on Jetson Thor wedges in CUDA), which is worse than
    slow — so the deadline, after which the child is killed, is what makes this
    safe to consult by default: callers treat ``None`` as "decode on the CPU".
    Cached, so the (possibly slow) probe runs once per process.
    """
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        return None
    for name in _hw_mjpeg_candidates():
        if not check_decoder_cli(name):
            continue
        try:
            result = subprocess.run(  # noqa: S603
                [
                    ffmpeg,
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-f",
                    "image2pipe",
                    "-c:v",
                    name,
                    "-i",
                    "pipe:0",
                    "-frames:v",
                    "1",
                    "-f",
                    "null",
                    "-",
                ],
                input=HW_PROBE_JPEG,
                capture_output=True,
                timeout=timeout,
                check=False,
            )
        except (subprocess.TimeoutExpired, OSError):
            continue  # hung or failed to launch → treat as unavailable
        if result.returncode == 0:
            return name
    return None


# Mapping from ROS image encoding to ffmpeg pixel format.
ROS_ENCODING_TO_PIX_FMT: dict[str, str] = {
    "rgb": "rgb24",
    "rgb8": "rgb24",
    "bgr": "bgr24",
    "bgr8": "bgr24",
    "mono": "gray",
    "mono8": "gray",
    "8uc1": "gray",
}


# ---------------------------------------------------------------------------
# Annex B access-unit splitter
# ---------------------------------------------------------------------------

_START_CODE_3 = b"\x00\x00\x01"
_H264_VCL_TYPES = frozenset({1, 2, 3, 4, 5})
# Non-VCL NAL types that may only appear at the start of an access unit
# (H.264 §7.4.1.2.3): SEI, SPS, PPS, AUD, prefix NAL, subset SPS.
_H264_AU_START_NONVCL = frozenset({6, 7, 8, 9, 14, 15})
_H265_MAX_VCL_TYPE = 31
# H.265 §7.4.2.4.4: VPS, SPS, PPS, AUD, prefix SEI.
_H265_AU_START_NONVCL = frozenset({32, 33, 34, 35, 39})


class AnnexBParser:
    """Split an Annex B byte stream into per-access-unit chunks.

    A new access unit starts at a VCL NAL that begins a picture
    (``first_mb_in_slice == 0`` / ``first_slice_segment_in_pic_flag``) or at a
    non-VCL NAL that may only open an AU (SPS/PPS/SEI/AUD/...), once the
    current AU holds at least one VCL NAL. Both 3- and 4-byte start codes are
    recognized — x264 uses a 4-byte code only on the first NAL of an AU, so
    scanning 4-byte codes alone misses the IDR slices behind SPS/PPS and
    merges each SPS-led IDR AU into the previous frame.
    """

    def __init__(self, codec: str) -> None:
        self._is_h265 = "265" in codec or "hevc" in codec
        self._buf = bytearray()
        self._scan_pos = 0
        self._has_vcl = False

    def _is_vcl(self, nal_header: int) -> bool:
        if self._is_h265:
            nal_type = (nal_header >> 1) & 0x3F
            return nal_type <= _H265_MAX_VCL_TYPE
        nal_type = nal_header & 0x1F
        return nal_type in _H264_VCL_TYPES

    def _starts_new_au(self, header_pos: int) -> bool:
        header = self._buf[header_pos]
        if self._is_h265:
            nal_type = (header >> 1) & 0x3F
            if nal_type <= _H265_MAX_VCL_TYPE:
                # first_slice_segment_in_pic_flag: first bit after 2-byte header.
                return bool(self._buf[header_pos + 2] & 0x80)
            return nal_type in _H265_AU_START_NONVCL
        nal_type = header & 0x1F
        if nal_type in _H264_VCL_TYPES:
            # first_mb_in_slice is Exp-Golomb-coded; a leading 1-bit means value 0.
            return bool(self._buf[header_pos + 1] & 0x80)
        return nal_type in _H264_AU_START_NONVCL

    def _scan(self, *, final: bool) -> list[bytes]:
        """Emit finished AUs from the buffer; the open AU stays at ``buf[0:]``."""
        buf = self._buf
        result: list[bytes] = []
        pos = self._scan_pos
        # Bytes needed past the start code to classify a NAL: header plus the
        # first payload byte (2-byte header for H.265).
        classify_len = 3 if self._is_h265 else 2
        while True:
            idx = buf.find(_START_CODE_3, pos)
            if idx == -1:
                # A start code may straddle the chunk boundary; rescan its tail.
                pos = max(pos, len(buf) - 2)
                break
            header_pos = idx + 3
            if header_pos + classify_len > len(buf) and not final:
                pos = idx
                break
            sc_start = idx - 1 if idx > 0 and buf[idx - 1] == 0 else idx
            classifiable = header_pos + classify_len <= len(buf)
            if sc_start > 0 and self._has_vcl and classifiable and self._starts_new_au(header_pos):
                result.append(bytes(buf[:sc_start]))
                del buf[:sc_start]
                header_pos -= sc_start
                self._has_vcl = False
            if header_pos < len(buf) and self._is_vcl(buf[header_pos]):
                self._has_vcl = True
            pos = header_pos
        self._scan_pos = pos
        return result

    def feed(self, data: bytes) -> list[bytes]:
        self._buf.extend(data)
        return self._scan(final=False)

    def flush(self) -> bytes | None:
        """Return any remaining data as a single final access unit."""
        items = self.flush_list()
        if not items:
            return None
        return b"".join(items)

    def flush_list(self) -> list[bytes]:
        """Return remaining data split into individual access units."""
        result = self._scan(final=True)
        if self._buf:
            result.append(bytes(self._buf))
            self._buf.clear()
        self._scan_pos = 0
        self._has_vcl = False
        return result


# IVF file header: 'DKIF', then version/header-length/fourcc/dimensions/etc.
_IVF_FILE_HEADER_LEN = 32
# Per-frame header: 4-byte little-endian frame size, then an 8-byte timestamp.
_IVF_FRAME_HEADER_LEN = 12


class IVFParser:
    """Split an IVF byte stream (``ffmpeg -f ivf``) into per-frame packets.

    VP9 and AV1 are emitted by ffmpeg in the IVF container rather than a raw
    Annex-B elementary stream, so their frame boundaries come from the 12-byte
    IVF frame headers (a 4-byte little-endian size prefix) instead of NAL start
    codes. Mirrors :class:`AnnexBParser`'s ``feed`` / ``flush_list`` interface so
    :class:`FFmpegVideoEncoder` can swap parsers by codec family.
    """

    def __init__(self) -> None:
        self._buf = bytearray()
        self._file_header_seen = False

    def feed(self, data: bytes) -> list[bytes]:
        self._buf.extend(data)
        return self._drain()

    def flush_list(self) -> list[bytes]:
        return self._drain()

    def _drain(self) -> list[bytes]:
        if not self._file_header_seen:
            if len(self._buf) < _IVF_FILE_HEADER_LEN:
                return []
            del self._buf[:_IVF_FILE_HEADER_LEN]
            self._file_header_seen = True
        frames: list[bytes] = []
        while len(self._buf) >= _IVF_FRAME_HEADER_LEN:
            frame_size = int.from_bytes(self._buf[0:4], "little")
            end = _IVF_FRAME_HEADER_LEN + frame_size
            if len(self._buf) < end:
                break
            frames.append(bytes(self._buf[_IVF_FRAME_HEADER_LEN:end]))
            del self._buf[:end]
        return frames


# ---------------------------------------------------------------------------
# Codec helpers
# ---------------------------------------------------------------------------

# Containers that carry each codec's packets unchanged, with their sizes.
_CODEC_TO_FORMAT: dict[str, str] = {
    "h264": "avi",
    "h265": "avi",
    "vp9": "ivf",
    "av1": "ivf",
}
_AVI_FOURCC: dict[str, bytes] = {
    "h264": b"H264",
    "h265": b"HEVC",
}
_IVF_FAMILIES = frozenset({"vp9", "av1"})
_IVF_FOURCC: dict[str, bytes] = {
    "vp9": b"VP90",
    "av1": b"AV01",
}


def _ivf_file_header(codec_family: str) -> bytes:
    """Build a 32-byte IVF file header for piping raw VP9/AV1 frames to ffmpeg."""
    fourcc = _IVF_FOURCC[codec_family]
    return struct.pack("<4sHH4sHHIIII", b"DKIF", 0, _IVF_FILE_HEADER_LEN, fourcc, 0, 0, 30, 1, 0, 0)


def _ivf_frame(packet: bytes, frame_index: int) -> bytes:
    """Wrap one raw VP9/AV1 packet in a 12-byte IVF frame header."""
    return struct.pack("<IQ", len(packet), frame_index) + packet


def _codec_family(codec_name: str) -> str:
    lower = codec_name.lower()
    if "264" in lower:
        return "h264"
    if "265" in lower or "hevc" in lower:
        return "h265"
    if "vp9" in lower:
        return "vp9"
    if "av1" in lower:
        return "av1"
    return "h264"


@lru_cache(maxsize=4)
def frame_sync_args(ffmpeg: str) -> list[str]:
    """Arguments that keep every frame as it is; ffmpeg 5.1 renamed the option."""
    try:
        result = subprocess.run(  # noqa: S603
            [ffmpeg, "-hide_banner", "-h", "full"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (subprocess.TimeoutExpired, OSError):
        return ["-vsync", "0"]
    help_text = f"{result.stdout}\n{result.stderr}"
    if "-fps_mode" in help_text:
        return ["-fps_mode", "passthrough"]
    return ["-vsync", "0"]


def _build_output_args(
    ffmpeg: str,
    codec_fam: str,
    codec_name: str,
    gop_size: int,
    options: dict[str, str],
    bit_rate: int | None,
    *,
    use_cuda: bool = False,
    extra_args: tuple[str, ...] = (),
) -> list[str]:
    """Build the shared encoder output arguments."""
    cmd: list[str] = [
        *frame_sync_args(ffmpeg),
        "-c:v",
        codec_name,
        "-g",
        str(gop_size),
        "-bf",
        "0",
        "-pix_fmt",
        "cuda" if use_cuda else "yuv420p",
    ]
    if use_cuda:
        # JPEG/MJPEG is full-range BT.470 B/G. Convert the range on the GPU
        # before NVENC, then keep matching metadata on the output stream.
        cmd.extend(["-color_range", "tv", "-colorspace", "bt470bg"])
    cmd.extend(["-fflags", "+flush_packets"])
    if bit_rate is not None:
        cmd.extend(["-b:v", str(bit_rate)])
    for key, value in options.items():
        cmd.extend([f"-{key}", value])
    cmd.extend(extra_args)

    cmd.extend(["-f", _CODEC_TO_FORMAT[codec_fam], "pipe:1"])
    return cmd


def _require_ffmpeg() -> str:
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raise VideoEncoderError(FFMPEG_MISSING)
    return ffmpeg


class _FrameWait:
    """How long to wait for the frame that belongs to the packet just written.

    A codec that returns one frame per packet answers every wait. One that buffers
    leaves the first few unanswered and then keeps pace, so stop waiting after a few
    misses instead of paying the timeout for every packet.
    """

    _FIRST_TIMEOUT_S = 1.0
    _TIMEOUT_S = 0.5
    _TIMEOUT_AFTER_MISS_S = 0.1
    _MAX_MISSES = 3

    def __init__(self) -> None:
        self._timeout_s = self._FIRST_TIMEOUT_S
        self._misses = 0

    def get(self, queue: Queue[_T]) -> _T | None:
        """Return the next item, or None if there is none (yet)."""
        try:
            if self._misses < self._MAX_MISSES:
                item = queue.get(timeout=self._timeout_s)
            else:
                item = queue.get_nowait()
        except Empty:
            self._misses += 1
            self._timeout_s = self._TIMEOUT_AFTER_MISS_S
            return None
        self._misses = 0
        self._timeout_s = self._TIMEOUT_S
        return item


# ---------------------------------------------------------------------------
# FFmpegVideoEncoder (unified: rawvideo, JPEG or image2pipe → video)
# ---------------------------------------------------------------------------

# Value for *input_pix_fmt* when every frame is a complete JPEG.
JPEG_INPUT = "mjpeg"

# Options that make an encoder return each frame's packet right away.
_LOW_LATENCY_OPTIONS: dict[str, dict[str, str]] = {
    "libx264": {"tune": "zerolatency"},
    # Older FFmpeg builds stay two frames behind without a single frame thread.
    "libx265": {"tune": "zerolatency", "x265-params": "frame-threads=1"},
    "h264_nvenc": {"delay": "0"},
    "hevc_nvenc": {"delay": "0"},
    "libvpx-vp9": {"lag-in-frames": "0"},
    "libaom-av1": {"lag-in-frames": "0"},
    "libsvtav1": {"svtav1-params": "pred-struct=1"},
}

# JPEG magic bytes.
_JPEG_MAGIC = b"\xff\xd8"
# PNG magic bytes.
_PNG_MAGIC = b"\x89PNG"

_CUDA_MJPEG_DECODER = "mjpeg_cuvid"
_CUDA_NVENC_ENCODERS = frozenset({"hevc_nvenc"})


def _use_cuda_mjpeg_path(
    *, codec_name: str, decode_codec: str | None, input_pix_fmt: str | None
) -> bool:
    """Return whether the tested CUDA-resident MJPEG→NVENC path is safe."""
    return (
        input_pix_fmt is None
        and decode_codec == _CUDA_MJPEG_DECODER
        and codec_name in _CUDA_NVENC_ENCODERS
    )


def probe_image_dimensions(data: bytes, *, use_ffprobe: bool = True) -> tuple[int, int]:
    """Extract (width, height) from a JPEG or PNG image header.

    Falls back to ffprobe if the header cannot be parsed and ``use_ffprobe`` is true.
    """
    if data[:2] == _JPEG_MAGIC:
        dims = parse_jpeg_dimensions(data)
        if dims:
            return dims
    elif data[:4] == _PNG_MAGIC and len(data) >= 24:
        width = int.from_bytes(data[16:20], "big")
        height = int.from_bytes(data[20:24], "big")
        return width, height

    if not use_ffprobe:
        raise VideoEncoderError("Cannot read image dimensions from JPEG or PNG header")
    return _ffprobe_image_dimensions(data)


def parse_jpeg_dimensions(data: bytes) -> tuple[int, int] | None:
    """Parse JPEG SOF marker for dimensions. Returns None on failure."""
    i = 2
    while i < len(data) - 9:
        if data[i] != 0xFF:
            return None
        marker = data[i + 1]
        # SOF0 (0xC0) or SOF2 (0xC2) — baseline or progressive.
        if marker in (0xC0, 0xC2):
            height = (data[i + 5] << 8) | data[i + 6]
            width = (data[i + 7] << 8) | data[i + 8]
            return width, height
        if marker == 0xD9:  # EOI
            return None
        # Skip over marker segment.
        seg_len = (data[i + 2] << 8) | data[i + 3]
        i += 2 + seg_len
    return None


def _ffprobe_image_dimensions(data: bytes) -> tuple[int, int]:
    """Probe image dimensions via ffprobe subprocess."""
    ffprobe = find_ffprobe()
    if not ffprobe:
        raise VideoEncoderError("ffprobe not found (needed for image dimension probing)")
    cmd = [
        ffprobe,
        "-hide_banner",
        "-loglevel",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height",
        "-of",
        "csv=p=0",
        "-i",
        "pipe:0",
    ]
    try:
        result = subprocess.run(  # noqa: S603
            cmd, input=data, capture_output=True, timeout=10, check=False
        )
        parts = result.stdout.decode("utf-8", errors="replace").strip().split(",")
        if len(parts) == 2:
            return int(parts[0]), int(parts[1])
    except (subprocess.TimeoutExpired, OSError, ValueError):
        pass
    raise VideoEncoderError("Cannot determine image dimensions")


def probe_image_pipe_decode(data: bytes, timeout: float = 5.0) -> bool:
    """Return whether ffmpeg can decode one image from ``image2pipe``."""
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        return False
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "image2pipe",
        "-i",
        "pipe:0",
        "-frames:v",
        "1",
        "-f",
        "null",
        "-",
    ]
    try:
        result = subprocess.run(  # noqa: S603
            cmd,
            input=data,
            capture_output=True,
            timeout=timeout,
            check=False,
        )
    except (subprocess.TimeoutExpired, OSError):
        return False
    return result.returncode == 0


class FFmpegVideoEncoder:
    """Encode frames to H.264/H.265 via a single ffmpeg process.

    When *input_pix_fmt* is ``None`` (the default), the encoder accepts
    JPEG/PNG bytes via ``image2pipe``. When set (e.g. ``"rgb24"``), it
    accepts raw pixel data of that format via ``rawvideo``; ``JPEG_INPUT``
    accepts one complete JPEG per frame.

    With *is_low_latency*, :meth:`encode` waits for the frame it was given, for live
    streams. Otherwise it returns whatever is ready, which keeps the caller and
    the encoder working in parallel.

    *decode_codec* (JPEG path only) forces the input decoder — pass a hardware
    MJPEG decoder from :func:`probe_hw_mjpeg_decoder` to offload JPEG decode off
    the CPU inside this same process; ``None`` lets ffmpeg pick the CPU decoder.
    The tested ``mjpeg_cuvid`` → ``hevc_nvenc`` combination also keeps frames
    on CUDA and performs the JPEG full-range conversion with CUDA filters.
    """

    def __init__(
        self,
        width: int,
        height: int,
        codec_name: str,
        quality: int = 28,
        target_fps: float = 30.0,
        gop_size: int = 30,
        *,
        preset: str | None = None,
        input_pix_fmt: str | None = None,
        scale: tuple[int, int] | None = None,
        decode_codec: str | None = None,
        extra_args: tuple[str, ...] = (),
        is_low_latency: bool = False,
    ) -> None:
        ffmpeg = _require_ffmpeg()
        codec_fam = _codec_family(codec_name)
        fps_int = max(round(target_fps), 1)
        options, bit_rate = build_encoder_options(codec_name, quality, width, height, preset=preset)
        if is_low_latency:
            options = {**options, **_LOW_LATENCY_OPTIONS.get(codec_name, {})}
        use_cuda = _use_cuda_mjpeg_path(
            codec_name=codec_name,
            decode_codec=decode_codec,
            input_pix_fmt=input_pix_fmt,
        )

        if input_pix_fmt == JPEG_INPUT:
            cmd: list[str] = [
                ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-noautorotate",
                *_AVI_INPUT_ARGS,
                "-r",
                str(fps_int),
                "-i",
                "pipe:0",
            ]
        elif input_pix_fmt is not None:
            # Raw pixel data (rgb24, bgr24, gray, etc.).
            cmd = [
                ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-pix_fmt",
                input_pix_fmt,
                "-s",
                f"{width}x{height}",
                "-r",
                str(fps_int),
                "-i",
                "pipe:0",
            ]
        else:
            # Compressed images (JPEG/PNG/etc.) — let ffmpeg detect the image codec,
            # or force a hardware MJPEG decoder to offload JPEG decode off the CPU.
            cmd = [
                ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-noautorotate",
                "-f",
                "image2pipe",
                "-probesize",
                "32",
            ]
            if use_cuda:
                cmd.extend(["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"])
            if decode_codec is not None:
                cmd.extend(["-c:v", decode_codec])
            cmd.extend(["-r", str(fps_int), "-i", "pipe:0"])

        filters: list[str] = []
        if scale is not None:
            sw, sh = scale
            filters.append(f"scale_cuda=w={sw}:h={sh}" if use_cuda else f"scale={sw}:{sh}")
        if use_cuda:
            filters.append("colorspace_cuda=range=tv")
        if filters:
            cmd.extend(["-vf", ",".join(filters)])

        cmd.extend(
            _build_output_args(
                ffmpeg,
                codec_fam,
                codec_name,
                gop_size,
                options,
                bit_rate,
                use_cuda=use_cuda,
                extra_args=extra_args,
            )
        )

        self.config = EncoderConfig(width=width, height=height, codec_name=codec_name)

        try:
            self._process = subprocess.Popen(  # noqa: S603
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
        except OSError as exc:
            raise VideoEncoderError(f"Failed to start ffmpeg: {exc}") from exc

        self._parser: AVIParser | IVFParser = (
            IVFParser() if codec_fam in _IVF_FAMILIES else AVIParser()
        )
        self._output_queue: Queue[bytes | None] = Queue()
        self._stderr_lines: list[str] = []

        self._stdout_thread = threading.Thread(target=self._read_stdout, daemon=True)
        self._stderr_thread = threading.Thread(target=self._read_stderr, daemon=True)
        self._stdout_thread.start()
        self._stderr_thread.start()

        self._is_jpeg_input = input_pix_fmt == JPEG_INPUT
        # ffmpeg's MJPEG decoder takes a frame much lower than the stream for one
        # field of an interlaced picture, so the header needs the real size.
        self._stream_header = (
            avi_stream_header(b"MJPG", width, height) if self._is_jpeg_input else b""
        )
        self._frame_wait = _FrameWait() if is_low_latency else None

    def _read_stdout(self) -> None:
        if self._process.stdout is None:
            return
        fd = self._process.stdout.fileno()
        # Dedicated thread: block on read (default pipe mode) instead of
        # spinning on a non-blocking fd with time.sleep — the poll loop burned
        # ~200 wakeups/s per encoder for no benefit and added output latency.
        try:
            while True:
                try:
                    chunk = os.read(fd, 65536)
                except OSError:
                    break
                if not chunk:
                    break
                for au in self._parser.feed(chunk):
                    self._output_queue.put(au)
            for au in self._parser.flush_list():
                self._output_queue.put(au)
        finally:
            self._output_queue.put(None)

    def _read_stderr(self) -> None:
        if self._process.stderr is None:
            return
        for raw_line in self._process.stderr:
            text = raw_line.decode(errors="replace").rstrip()
            if text:
                self._stderr_lines.append(text)

    def encode(self, frame: bytes) -> bytes | None:
        """Write *frame* bytes to ffmpeg stdin and return one access unit (or None).

        Unless the encoder is low-latency, the output queue is drained
        non-blocking: waiting here would serialize Python with the encoder, so a
        frame's access unit is typically returned by a later ``encode`` call and
        the tail by ``flush_packets``.
        """
        if self._process.stdin is None:
            raise VideoEncoderError("ffmpeg stdin is not available")
        if self._is_jpeg_input:
            frame = self._stream_header + avi_frame(frame)
            self._stream_header = b""
        try:
            self._process.stdin.write(frame)
            self._process.stdin.flush()
        except (BrokenPipeError, OSError, ValueError) as exc:
            stderr_tail = "\n".join(self._stderr_lines[-5:])
            raise VideoEncoderError(f"ffmpeg process died unexpectedly:\n{stderr_tail}") from exc

        if self._frame_wait is not None:
            au = self._frame_wait.get(self._output_queue)
            if au is None and self._process.poll() is None:
                return None
        else:
            try:
                au = self._output_queue.get_nowait()
            except Empty:
                return None

        if au is None:
            stderr_tail = "\n".join(self._stderr_lines[-5:])
            raise VideoEncoderError(f"ffmpeg exited prematurely:\n{stderr_tail}")
        return au

    def flush_packets(self) -> list[bytes]:
        """Close the encoder and return all remaining access units."""
        if self._process.stdin and not self._process.stdin.closed:
            with contextlib.suppress(OSError):
                self._process.stdin.close()

        self._stdout_thread.join(timeout=10)
        self._stderr_thread.join(timeout=5)
        try:
            self._process.wait(timeout=10)
        except subprocess.TimeoutExpired as exc:
            self.close()
            raise VideoEncoderError("ffmpeg timed out while flushing encoder output") from exc

        if self._stdout_thread.is_alive() or self._stderr_thread.is_alive():
            raise VideoEncoderError("ffmpeg output readers did not finish while flushing")

        if self._process.returncode and self._process.returncode != 0:
            stderr_tail = "\n".join(self._stderr_lines[-5:])
            raise VideoEncoderError(
                f"ffmpeg exited with code {self._process.returncode}:\n{stderr_tail}"
            )

        packets: list[bytes] = []
        while True:
            try:
                item = self._output_queue.get_nowait()
            except Empty as exc:
                raise VideoEncoderError("ffmpeg output ended without an EOF marker") from exc
            if item is None:
                break
            packets.append(item)

        return packets

    def close(self) -> None:
        """Terminate the ffmpeg subprocess if it is still running (idempotent)."""
        try:
            if self._process.poll() is None:
                self._process.kill()
                self._process.wait(timeout=2)
        except Exception:  # noqa: BLE001, S110
            pass

    def __del__(self) -> None:
        self.close()


# ---------------------------------------------------------------------------
# FFmpegVideoDecompressor (H.264/H.265/VP9/AV1 → Image)
# ---------------------------------------------------------------------------

_JPEG_EOI = b"\xff\xd9"
_SPS_NAL_TYPES: dict[str, int] = {"h264": 7, "h265": 33}


@dataclass(frozen=True, slots=True)
class _PacketContent:
    sps: bytes | None
    """Sequence parameter set, without its start code."""
    has_slice: bool
    has_b_slice: bool = False


def _inspect_packet(packet: bytes, codec_family: str) -> _PacketContent:
    """Look at the NAL units of an H.264/H.265 packet up to its first coded slice."""
    sps: bytes | None = None
    start = packet.find(_START_CODE_3)
    while start != -1:
        header_pos = start + len(_START_CODE_3)
        if header_pos >= len(packet):
            break
        header = packet[header_pos]
        nal_type = (header >> 1) & 0x3F if codec_family == "h265" else header & 0x1F
        is_slice = (
            nal_type <= _H265_MAX_VCL_TYPE
            if codec_family == "h265"
            else nal_type in _H264_VCL_TYPES
        )
        if is_slice:
            return _PacketContent(
                sps,
                has_slice=True,
                has_b_slice=codec_family == "h264" and is_h264_b_slice(packet[header_pos:]),
            )
        end = packet.find(_START_CODE_3, header_pos)
        if nal_type == _SPS_NAL_TYPES[codec_family]:
            # A longer start code leaves its first zero on the previous unit.
            sps = packet[header_pos : end if end != -1 else None].rstrip(b"\0")
        start = end
    return _PacketContent(sps, has_slice=False)


# Deeper reordering needs more B-frames in a row than encoders use by default.
_MAX_UNSTATED_REORDER_FRAMES = 2


def _sps_to_reorder_frames(sps: bytes, codec_family: str) -> int | None:
    try:
        if codec_family == "h265":
            return h265_sps_to_reorder_frames(sps)
        return h264_sps_to_reorder_frames(sps)
    except ValueError as exc:
        # The decoder rejects these too, and starts at the next intact one.
        logger.debug("Unreadable %s sequence parameter set: %s", codec_family, exc)
        return 0


_FRAME_INDEX_PATTERN = re.compile(rb"frame:\d+ +pts:(\d+)")


@lru_cache(maxsize=4)
def _frame_index_args(ffmpeg: str) -> tuple[str, ...]:
    """Arguments that print each decoded frame's packet index on stderr.

    Needs the ``direct`` option of ffmpeg 4.4; empty for older versions, which would
    hold the lines back.
    """
    try:
        result = subprocess.run(  # noqa: S603
            [ffmpeg, "-hide_banner", "-h", "filter=metadata"],
            capture_output=True,
            timeout=5,
            check=False,
        )
    except (subprocess.TimeoutExpired, OSError):
        return ()
    if b" direct " not in result.stdout:
        return ()
    # The filter only prints frames that have metadata, so add some.
    return ("-vf", r"metadata=add:key=i:value=0,metadata=print:file=pipe\\:2:direct=1")


@dataclass(frozen=True, slots=True)
class _DecodedFrame:
    frame: DecompressedFrame
    packet_index: int | None


class FFmpegVideoDecompressor:
    """Decompresses video to JPEG or raw RGB using an ffmpeg subprocess.

    Implements ``VideoDecompressorProtocol``. Frames come back in packet order;
    ``DecompressedFrame.skipped_packets`` tells callers which packets gave none.
    """

    def __init__(
        self,
        video_format: str = "compressed",
        jpeg_quality: int = 90,
    ) -> None:
        self._video_format = video_format
        self._jpeg_quality = jpeg_quality
        self._process: subprocess.Popen[bytes] | None = None
        self._stderr_lines: list[str] = []
        self._stdout_thread: threading.Thread | None = None
        self._stderr_thread: threading.Thread | None = None
        self._pending_frames: deque[DecompressedFrame] = deque()
        self._unreported_packets = 0
        self._reset_process_state()

    def _start_process(self, codec_family: str) -> None:
        ffmpeg = _require_ffmpeg()
        # Decoding frames in parallel holds each one back until later packets arrive.
        # AV1 decoders have no slice threads, so they get a single one.
        threading_args = ("-threads", "1") if codec_family == "av1" else ("-thread_type", "slice")
        input_args = (
            (*_NO_PROBE_ARGS, "-f", "ivf") if codec_family in _IVF_FAMILIES else _AVI_INPUT_ARGS
        )
        if self._video_format == "compressed":
            q = max(1, 31 - self._jpeg_quality * 31 // 100)
            output_args = ("-c:v", "mjpeg", "-thread_type", "slice", "-q:v", str(q))
        else:
            # PPM: rgb24 pixels behind a header that carries the dimensions.
            output_args = ("-c:v", "ppm", "-pix_fmt", "rgb24")

        index_args = _frame_index_args(ffmpeg)
        self._has_frame_index = bool(index_args)
        cmd: list[str] = [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            *threading_args,
            *input_args,
            "-i",
            "pipe:0",
            *frame_sync_args(ffmpeg),
            *index_args,
            *output_args,
            "-f",
            "image2pipe",
            "-flush_packets",
            "1",
            "pipe:1",
        ]

        try:
            self._process = subprocess.Popen(  # noqa: S603
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
        except OSError as exc:
            raise VideoEncoderError(f"Failed to start ffmpeg decoder: {exc}") from exc

        self._stdout_thread = threading.Thread(target=self._read_stdout, daemon=True)
        self._stderr_thread = threading.Thread(target=self._read_stderr, daemon=True)
        self._stdout_thread.start()
        self._stderr_thread.start()

    def _reset_process_state(self) -> None:
        """Forget a completed decoder before starting another."""
        self._process = None
        self._stdout_thread = None
        self._stderr_thread = None
        self._output_queue: Queue[_DecodedFrame | None] = Queue()
        self._frame_index_queue: Queue[int] = Queue()
        self._has_frame_index = False
        self._frame_wait = _FrameWait()
        self._stderr_lines.clear()
        self._codec_family: str | None = None
        self._sps: bytes | None = None
        self._is_header_written = False
        self._is_ivf_input = False
        self._packets_written = 0
        self._packets_answered = 0
        # Images leave a decoder that reorders frames this many packets late.
        self._reorder_delay: int | None = None
        self._reorder_frames: int | None = 0
        self._has_b_slices = False
        self._first_image_packet: int | None = None

    def _format_packet(self, video_data: bytes, codec_family: str) -> bytes:
        """Frame a packet so that ffmpeg knows where it ends."""
        if not self._is_header_written and video_data.startswith(b"DKIF"):
            self._is_ivf_input = True
        if self._is_ivf_input:
            return video_data
        header = b""
        if codec_family in _IVF_FAMILIES:
            if not self._is_header_written:
                header = _ivf_file_header(codec_family)
            framed = _ivf_frame(video_data, self._packets_written)
        else:
            if not self._is_header_written:
                # The decoder takes the real dimensions from the stream itself.
                header = avi_stream_header(_AVI_FOURCC[codec_family], 640, 480)
            framed = avi_frame(video_data)
        self._is_header_written = True
        return header + framed

    def _read_stdout(self) -> None:
        if self._process is None or self._process.stdout is None:
            return
        output_queue = self._output_queue
        frames = (
            _read_jpeg_frames(self._process.stdout)
            if self._video_format == "compressed"
            else _read_ppm_frames(self._process.stdout)
        )
        try:
            for frame in frames:
                output_queue.put(_DecodedFrame(frame, self._next_frame_index()))
        finally:
            output_queue.put(None)  # sentinel

    def _read_stderr(self) -> None:
        if self._process is None or self._process.stderr is None:
            return
        for line in self._process.stderr:
            if match := _FRAME_INDEX_PATTERN.search(line):
                self._frame_index_queue.put(int(match[1]))
            elif line != b"i=0\n":
                self._stderr_lines.append(line.decode(errors="replace").rstrip())

    def _next_frame_index(self) -> int | None:
        if not self._has_frame_index or self._is_ivf_input:
            return None
        try:
            # ffmpeg prints the index before it encodes the image.
            return self._frame_index_queue.get(timeout=1.0)
        except Empty:
            return None

    def _with_skipped_packets(self, decoded: _DecodedFrame) -> DecompressedFrame:
        position = self._packets_answered
        if decoded.packet_index is not None:
            if self._reorder_delay is None:
                # A longer gap means that damaged packets came first.
                gap = decoded.packet_index - (self._first_image_packet or 0)
                reorder_frames = self._reorder_frames
                if reorder_frames is None:
                    reorder_frames = int(self._has_b_slices)
                self._reorder_delay = max(0, min(gap, reorder_frames))
            elif self._reorder_frames is None and self._has_b_slices:
                # ffmpeg finds out about the reordering as it goes, and starts to wait.
                delay = min(decoded.packet_index - position, _MAX_UNSTATED_REORDER_FRAMES)
                self._reorder_delay = max(self._reorder_delay, delay)
            position = max(position, decoded.packet_index - self._reorder_delay)
        skipped = self._unreported_packets + position - self._packets_answered
        self._unreported_packets = 0
        self._packets_answered = position + 1
        return replace(decoded.frame, skipped_packets=skipped)

    def decompress(self, video_data: bytes, codec: str) -> DecompressedFrame | None:
        has_slice = self._write_packet(video_data, codec)
        if self._pending_frames:
            return self._pending_frames.popleft()
        if not has_slice:
            return None
        decoded = self._frame_wait.get(self._output_queue)
        return None if decoded is None else self._with_skipped_packets(decoded)

    def decompress_keyframe(self, video_data: bytes, codec: str) -> DecompressedFrame | None:
        """Decompress one keyframe that no other packet follows, without waiting for one."""
        self._write_packet(video_data, codec)
        frames = self.flush()
        return frames[0] if frames else None

    def _write_packet(self, video_data: bytes, codec: str) -> bool:
        """Send a packet to ffmpeg; return whether it should give a frame."""
        codec_family = _codec_family(codec)
        sps: bytes | None = None
        has_slice = True
        has_b_slice = False
        if codec_family in _SPS_NAL_TYPES:
            content = _inspect_packet(video_data, codec_family)
            sps, has_slice = content.sps, content.has_slice
            has_b_slice = content.has_b_slice

        if self._process is not None and (
            self._codec_family != codec_family
            or (sps is not None and self._sps is not None and sps != self._sps)
        ):
            # ffmpeg fixes the input codec and the output size at process start, but
            # a channel may switch either after a camera reconfiguration. Drain the
            # old process instead of losing its frames or rescaling the new ones.
            self._pending_frames.extend(self.flush())

        if self._process is None:
            if sps is None and codec_family in _SPS_NAL_TYPES:
                # A recording can start between keyframes; nothing decodes until one.
                self._unreported_packets += 1
                return False
            self._codec_family = codec_family
            self._start_process(codec_family)
        if sps is not None:
            self._sps = sps
            self._reorder_frames = _sps_to_reorder_frames(sps, codec_family)

        if self._process is None or self._process.stdin is None:
            raise VideoEncoderError("ffmpeg process not started")

        try:
            self._process.stdin.write(self._format_packet(video_data, codec_family))
            self._process.stdin.flush()
        except (BrokenPipeError, OSError, ValueError) as exc:
            stderr_tail = "\n".join(self._stderr_lines[-5:])
            raise VideoEncoderError(
                f"ffmpeg decoder process died unexpectedly:\n{stderr_tail}"
            ) from exc
        if has_slice and self._first_image_packet is None:
            self._first_image_packet = self._packets_written
        self._has_b_slices |= has_b_slice
        self._packets_written += 1
        return has_slice

    def flush(self) -> list[DecompressedFrame]:
        frames: list[DecompressedFrame] = list(self._pending_frames)
        self._pending_frames.clear()
        if self._process is None:
            return frames

        if self._process.stdin and not self._process.stdin.closed:
            with contextlib.suppress(OSError):
                self._process.stdin.close()

        while True:
            try:
                decoded = self._output_queue.get(timeout=5.0)
                if decoded is None:
                    break
                frames.append(self._with_skipped_packets(decoded))
            except Empty:
                break

        self._process.wait(timeout=5)
        if self._stdout_thread is not None:
            self._stdout_thread.join(timeout=5)
        if self._stderr_thread is not None:
            self._stderr_thread.join(timeout=5)
        self._unreported_packets += max(0, self._packets_written - self._packets_answered)
        self._reset_process_state()
        return frames

    def close(self) -> None:
        """Stop the decoder and drop the frames that are still in it."""
        self._pending_frames.clear()
        self._unreported_packets = 0
        if self._process is None:
            return
        self._process.kill()
        self._process.wait(timeout=5)
        for thread in (self._stdout_thread, self._stderr_thread):
            if thread is not None:
                thread.join(timeout=5)
        for stream in (self._process.stdin, self._process.stdout, self._process.stderr):
            if stream is not None:
                with contextlib.suppress(OSError):
                    stream.close()
        self._reset_process_state()

    def __del__(self) -> None:
        try:
            if self._process and self._process.poll() is None:
                self._process.kill()
                self._process.wait(timeout=2)
        except Exception:  # noqa: BLE001, S110
            pass


def _read_jpeg_frames(stream: IO[bytes]) -> Iterator[DecompressedFrame]:
    """Split concatenated JPEGs; ffmpeg's encoder writes no markers inside the scan."""
    fd = stream.fileno()
    buf = bytearray()
    while chunk := os.read(fd, 1 << 20):
        scan_pos = max(0, len(buf) - 1)
        buf.extend(chunk)
        while (eoi := buf.find(_JPEG_EOI, scan_pos)) != -1:
            jpeg = bytes(buf[: eoi + 2])
            del buf[: eoi + 2]
            scan_pos = 0
            width, height = parse_jpeg_dimensions(jpeg) or (0, 0)
            yield DecompressedFrame(data=jpeg, width=width, height=height, is_jpeg=True)


def _read_ppm_frames(stream: IO[bytes]) -> Iterator[DecompressedFrame]:
    """Read ``P6\\n<width> <height>\\n255\\n<rgb24>`` images."""
    while stream.readline():
        width, height = map(int, stream.readline().split())
        stream.readline()
        size = width * height * 3
        data = stream.read(size)
        if len(data) < size:
            return
        yield DecompressedFrame(data=data, width=width, height=height, is_jpeg=False)
