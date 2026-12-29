"""Lazy MP4 writer helpers for the CLI video exporter."""

from __future__ import annotations

import contextlib
import subprocess
import threading
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

from mcap_codec_support.video.common import (
    EncoderBackend,
    EncoderConfig,
    VideoCodec,
    VideoEncoderError,
    build_encoder_options,
    raw_image_to_buffer,
    resolve_encoder_for_backend,
)
from mcap_codec_support.video.compression import decode_image_to_rgb24
from mcap_codec_support.video.ffmpeg import (
    FFMPEG_MISSING,
    ROS_ENCODING_TO_PIX_FMT,
    find_ffmpeg,
    frame_sync_args,
    probe_encoder_cli,
)
from mcap_codec_support.video.schemas import COMPRESSED_SCHEMAS, IMAGE_SCHEMAS

from pymcap_cli.exporters._matroska import matroska_frame_header, matroska_header

if TYPE_CHECKING:
    import os
    from pathlib import Path

    from mcap_codec_support._protocols import CompressedImageMsg, RawImageMessage

_GOP_SIZE = 60
# FFmpeg's MP4 writer loses the timing after a frame of 2**31 microseconds or more.
_MAX_FRAME_DURATION_US = 2_000_000_000
_MAX_GAP_US = 24 * 3600 * 1_000_000


@dataclass(frozen=True, slots=True)
class _Frame:
    """Tightly packed pixels."""

    pix_fmt: str
    width: int
    height: int
    data: bytes


def _pack_raw_image(decoded: RawImageMessage) -> _Frame:
    """Drop the row padding of a raw ROS Image."""
    buffer = raw_image_to_buffer(decoded)
    data = buffer.data[: buffer.step * buffer.height]
    if buffer.step != buffer.row_bytes:
        data = b"".join(
            data[start : start + buffer.row_bytes] for start in range(0, len(data), buffer.step)
        )
    pix_fmt = ROS_ENCODING_TO_PIX_FMT[buffer.encoding]
    return _Frame(pix_fmt, buffer.width, buffer.height, data)


def _decode_message(decoded: RawImageMessage | CompressedImageMsg, schema_name: str) -> _Frame:
    if schema_name in COMPRESSED_SCHEMAS:
        data, width, height = decode_image_to_rgb24(bytes(decoded.data))
        return _Frame("rgb24", width, height, data)
    return _pack_raw_image(cast("RawImageMessage", decoded))


def _convert_frame(frame: _Frame, *, pix_fmt: str, width: int, height: int) -> _Frame:
    """Resize and convert a frame that differs from the one the video started with."""
    from PIL import Image  # noqa: PLC0415

    modes = {"rgb24": ("RGB", "RGB"), "bgr24": ("RGB", "BGR"), "gray": ("L", "L")}
    mode, raw_mode = modes[frame.pix_fmt]
    image = Image.frombytes(mode, (frame.width, frame.height), frame.data, "raw", raw_mode)
    target_mode, target_raw_mode = modes[pix_fmt]
    image = image.convert(target_mode).resize((width, height), Image.Resampling.BILINEAR)
    return _Frame(pix_fmt, width, height, image.tobytes("raw", target_raw_mode))


class FFmpegMp4Encoder:
    """Encode timestamped raw frames to an MP4 file via an ffmpeg subprocess."""

    def __init__(
        self,
        output_path: os.PathLike[str] | str,
        *,
        width: int,
        height: int,
        codec_name: str,
        quality: int = 28,
        input_pix_fmt: str = "rgb24",
    ) -> None:
        ffmpeg = find_ffmpeg()
        if ffmpeg is None:
            raise VideoEncoderError(FFMPEG_MISSING)

        output_width, output_height = _even_dimensions(width, height)
        preset = "medium" if codec_name in {"libx264", "libx265"} else None
        options, bit_rate = build_encoder_options(
            codec_name, quality, output_width, output_height, preset=preset
        )

        cmd: list[str] = [
            *(ffmpeg, "-hide_banner", "-loglevel", "error", "-y"),
            *("-f", "matroska", "-i", "pipe:0"),
        ]
        if (output_width, output_height) != (width, height):
            cmd.extend(["-vf", f"scale={output_width}:{output_height}"])
        # Keep the recorded timing: no evened-out, duplicated or dropped frames.
        cmd.extend(frame_sync_args(ffmpeg))
        cmd.extend(["-enc_time_base", "1:1000000", "-video_track_timescale", "1000000"])
        cmd.extend(["-c:v", codec_name, "-pix_fmt", "yuv420p", "-g", str(_GOP_SIZE), "-bf", "0"])
        if bit_rate is not None:
            cmd.extend(["-b:v", str(bit_rate)])
        for key, value in options.items():
            cmd.extend([f"-{key}", value])
        cmd.extend(["-movflags", "+faststart", "-f", "mp4", str(output_path)])

        self.output_path = output_path
        self.config = EncoderConfig(width=output_width, height=output_height, codec_name=codec_name)
        self._stderr_lines: list[str] = []
        self._stream_header = matroska_header(input_pix_fmt, width, height)

        self._process = subprocess.Popen(  # noqa: S603
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )

        self._stderr_thread = threading.Thread(target=self._read_stderr, daemon=True)
        self._stderr_thread.start()

    def _read_stderr(self) -> None:
        if self._process.stderr is None:
            return
        for raw in iter(self._process.stderr.readline, b""):
            line = raw.decode("utf-8", errors="replace").rstrip()
            if line:
                self._stderr_lines.append(line)
        self._process.stderr.close()

    def write_frame(self, frame_bytes: bytes, timestamp_us: int) -> None:
        """Write one input frame to ffmpeg stdin."""
        if self._process.stdin is None or self._process.stdin.closed:
            raise VideoEncoderError("ffmpeg process stdin is closed")
        try:
            self._process.stdin.write(
                self._stream_header + matroska_frame_header(len(frame_bytes), timestamp_us)
            )
            self._process.stdin.write(frame_bytes)
        except OSError as exc:
            stderr_tail = "\n".join(self._stderr_lines[-5:])
            raise VideoEncoderError(f"ffmpeg subprocess exited mid-stream:\n{stderr_tail}") from exc
        self._stream_header = b""

    def close(self) -> None:
        if self._process.poll() is not None and self._process.stdin is None:
            return
        if self._process.stdin and not self._process.stdin.closed:
            with contextlib.suppress(OSError):
                self._process.stdin.close()
        try:
            self._process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            self._process.kill()
            self._process.wait(timeout=5)
            raise VideoEncoderError("ffmpeg subprocess did not exit cleanly; killed") from None
        self._stderr_thread.join(timeout=5)
        if self._process.returncode != 0:
            stderr_tail = "\n".join(self._stderr_lines[-10:])
            raise VideoEncoderError(
                f"ffmpeg exited with code {self._process.returncode}:\n{stderr_tail}"
            )

    def __del__(self) -> None:
        try:
            if self._process and self._process.poll() is None:
                self._process.kill()
                self._process.wait(timeout=2)
        except Exception:  # noqa: BLE001, S110
            pass


class VideoFileWriterSession:
    """Lazy per-topic MP4 writer that keeps the recorded frame timing."""

    def __init__(
        self,
        path: Path,
        *,
        codec: VideoCodec,
        encoder_backend: EncoderBackend,
        quality: int,
    ) -> None:
        self.path = path
        self._codec = codec
        self._encoder_backend = encoder_backend
        self._quality = quality
        self._encoder: FFmpegMp4Encoder | None = None
        self._first_frame: _Frame | None = None
        self._first_log_time_ns = 0
        self._last_timestamp_us = -1
        self._last_data = b""
        self._frame_count = 0

    def write_message(
        self,
        decoded: RawImageMessage | CompressedImageMsg,
        schema_name: str,
        log_time_ns: int,
    ) -> None:
        if schema_name not in IMAGE_SCHEMAS:
            raise VideoEncoderError(f"Unexpected image schema {schema_name!r}")

        frame = _decode_message(decoded, schema_name)
        if self._encoder is None or self._first_frame is None:
            self._encoder = self._open(frame)
            self._first_frame = _Frame(frame.pix_fmt, frame.width, frame.height, b"")
            self._first_log_time_ns = log_time_ns

        first = self._first_frame
        if (frame.pix_fmt, frame.width, frame.height) != (
            first.pix_fmt,
            first.width,
            first.height,
        ):
            frame = _convert_frame(
                frame, pix_fmt=first.pix_fmt, width=first.width, height=first.height
            )

        # Timestamps must increase, even when messages share a log time.
        elapsed_us = (log_time_ns - self._first_log_time_ns) // 1000
        timestamp_us = max(elapsed_us, self._last_timestamp_us + 1)
        if self._frame_count:
            self._hold_last_frame(self._encoder, timestamp_us)
        self._encoder.write_frame(frame.data, timestamp_us)
        self._last_timestamp_us = timestamp_us
        self._last_data = frame.data
        self._frame_count += 1

    def _hold_last_frame(self, encoder: FFmpegMp4Encoder, until_us: int) -> None:
        """Repeat the last frame during a pause that is too long for a single one."""
        gap_us = until_us - self._last_timestamp_us
        if gap_us > _MAX_GAP_US:
            raise VideoEncoderError(
                f"Two images are {gap_us / 3_600_000_000:.0f} hours apart, which is too long for "
                "a video. Export the parts separately with --start and --end"
            )
        for timestamp_us in range(
            self._last_timestamp_us + _MAX_FRAME_DURATION_US, until_us, _MAX_FRAME_DURATION_US
        ):
            encoder.write_frame(self._last_data, timestamp_us)

    def _open(self, frame: _Frame) -> FFmpegMp4Encoder:
        if find_ffmpeg() is None:
            raise VideoEncoderError(FFMPEG_MISSING)
        encoder_name = resolve_encoder_for_backend(
            self._codec.value, self._encoder_backend.value, test_fn=probe_encoder_cli
        )
        return FFmpegMp4Encoder(
            self.path,
            width=frame.width,
            height=frame.height,
            codec_name=encoder_name,
            quality=self._quality,
            input_pix_fmt=frame.pix_fmt,
        )

    def close(self) -> int:
        if self._encoder is None:
            return 0
        self._encoder.close()
        return self._frame_count


def _even_dimensions(width: int, height: int) -> tuple[int, int]:
    width -= width % 2
    height -= height % 2
    if width < 2 or height < 2:
        raise VideoEncoderError(f"Source frame too small ({width}x{height}) for video encoding")
    return width, height
