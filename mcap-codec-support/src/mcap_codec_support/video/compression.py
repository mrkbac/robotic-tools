"""Video compression, image transcoding, and decompressor selection helpers."""

from __future__ import annotations

import io
from collections import deque
from typing import TYPE_CHECKING, Any, Literal

from mcap_codec_support._schemas import normalize_schema_name
from mcap_codec_support.video.common import (
    DEFAULT_FPS,
    DEFAULT_GOP_SIZE,
    EncoderMode,
    VideoEncoderError,
    calculate_downscale_dimensions,
    raw_image_to_buffer,
    raw_image_to_pil,
    validate_jpeg_boundaries,
)
from mcap_codec_support.video.schemas import COMPRESSED_SCHEMAS

try:
    from PIL.Image import Resampling as _Resampling

    _PIL_BILINEAR = _Resampling.BILINEAR
except ImportError:
    _PIL_BILINEAR = None  # ``raw_image_to_pil`` raises if Pillow is missing.

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator
    from concurrent.futures import Future, ThreadPoolExecutor

    from small_mcap import DecodedMessage

    from mcap_codec_support._protocols import (
        DecodableImageMessage,
        DecompressedFrame,
        RawImageMessage,
        VideoCompressionBackend,
        VideoDecompressorProtocol,
    )
    from mcap_codec_support.video.ffmpeg import FFmpegVideoEncoder


class _FfmpegCliCompressionBackend:
    label = "ffmpeg-cli"
    prefetch_supported = False

    def __init__(self) -> None:
        self._topic_pix_fmt: dict[str, str | None] = {}
        self._compressed_topic_modes: dict[str, Literal["pipe", "rgb24"]] = {}

    def get_pix_fmt(self, topic: str) -> str | None:
        return self._topic_pix_fmt.get(topic)

    def test_encoder(self, encoder_name: str) -> bool:
        from mcap_codec_support.video.ffmpeg import probe_encoder_cli  # noqa: PLC0415

        return probe_encoder_cli(encoder_name)

    def resolve_encoder(self, codec: str) -> str:
        from mcap_codec_support.video.ffmpeg import resolve_encoder  # noqa: PLC0415

        return resolve_encoder(codec)

    def decode_compressed(self, data: bytes) -> tuple[bytes, int, int]:
        if data.startswith(b"\xff\xd8"):
            from mcap_codec_support.video.jpeg import validate_jpeg  # noqa: PLC0415

            return data, *validate_jpeg(data)

        from mcap_codec_support.video.ffmpeg import probe_image_dimensions  # noqa: PLC0415

        width, height = probe_image_dimensions(data)
        return data, width, height

    def decode_image(self, msg: DecodableImageMessage, schema_name: str) -> tuple[bytes, int, int]:
        data = bytes(msg.decoded_message.data)
        topic = msg.channel.topic

        if schema_name in COMPRESSED_SCHEMAS:
            validate_jpeg_boundaries(data, msg.decoded_message.format)
            if data.startswith(b"\xff\xd8"):
                from mcap_codec_support.video.ffmpeg import JPEG_INPUT  # noqa: PLC0415
                from mcap_codec_support.video.jpeg import (  # noqa: PLC0415
                    decode_jpeg_to_rgb24,
                    is_self_contained_jpeg,
                )

                if not is_self_contained_jpeg(data):
                    self._topic_pix_fmt[topic] = "rgb24"
                    return decode_jpeg_to_rgb24(data)
                self._topic_pix_fmt[topic] = JPEG_INPUT
                return self.decode_compressed(data)
            mode = self._compressed_topic_modes.get(topic)
            if mode == "rgb24":
                self._topic_pix_fmt[topic] = "rgb24"
                return decode_image_to_rgb24(data)
            if mode == "pipe":
                self._topic_pix_fmt[topic] = None
                frame, width, height = self.decode_compressed(data)
                return frame, width, height

            frame, width, height = self.decode_compressed(data)
            if _is_image2pipe_fast_path(data) or _ffmpeg_can_pipe_image(data):
                self._compressed_topic_modes[topic] = "pipe"
                self._topic_pix_fmt[topic] = None
                return frame, width, height

            self._compressed_topic_modes[topic] = "rgb24"
            self._topic_pix_fmt[topic] = "rgb24"
            return decode_image_to_rgb24(data)

        from mcap_codec_support.video.ffmpeg import ROS_ENCODING_TO_PIX_FMT  # noqa: PLC0415

        buffer = raw_image_to_buffer(msg.decoded_message)
        encoding = buffer.encoding
        pix_fmt = ROS_ENCODING_TO_PIX_FMT.get(encoding)
        if not pix_fmt:
            raise VideoEncoderError(f"Unsupported image encoding: {msg.decoded_message.encoding}")
        self._topic_pix_fmt[topic] = pix_fmt
        if buffer.step == buffer.row_bytes:
            return buffer.data[: buffer.row_bytes * buffer.height], buffer.width, buffer.height

        packed = bytearray(buffer.row_bytes * buffer.height)
        for row in range(buffer.height):
            source_start = row * buffer.step
            target_start = row * buffer.row_bytes
            packed[target_start : target_start + buffer.row_bytes] = buffer.data[
                source_start : source_start + buffer.row_bytes
            ]
        return bytes(packed), buffer.width, buffer.height

    def create_encoder(
        self,
        width: int,
        height: int,
        codec_name: str,
        quality: int,
        *,
        input_pix_fmt: str | None = None,
        scale: tuple[int, int] | None = None,
        extra_args: tuple[str, ...] = (),
        is_low_latency: bool = False,
    ) -> FFmpegVideoEncoder:
        from mcap_codec_support.video.ffmpeg import FFmpegVideoEncoder  # noqa: PLC0415

        return FFmpegVideoEncoder(
            width=width,
            height=height,
            codec_name=codec_name,
            quality=quality,
            target_fps=DEFAULT_FPS,
            gop_size=DEFAULT_GOP_SIZE,
            input_pix_fmt=input_pix_fmt,
            scale=scale,
            extra_args=extra_args,
            is_low_latency=is_low_latency,
        )


def create_video_compression_backend(
    mode: EncoderMode, codec: str, *, do_video: bool
) -> VideoCompressionBackend:
    """Select the roscompress video backend.

    ``AUTO`` first tries the Jetson GStreamer JPEG-decode + encode pipeline when
    its timed liveness probe succeeds. That path is fastest on Jetson because it
    avoids CPU JPEG decode for compressed camera topics. Everywhere else it uses
    ffmpeg, which picks a hardware encoder itself when one works.
    """
    if mode is EncoderMode.GSTREAMER:
        from mcap_codec_support.video.gstreamer import GStreamerCompressionBackend  # noqa: PLC0415

        return GStreamerCompressionBackend()

    if mode is EncoderMode.AUTO and do_video:
        gstreamer_backend = _create_gstreamer_backend_if_healthy(codec)
        if gstreamer_backend is not None:
            return gstreamer_backend
    return _FfmpegCliCompressionBackend()


def _create_gstreamer_backend_if_healthy(codec: str) -> VideoCompressionBackend | None:
    try:
        from mcap_codec_support.video.gstreamer import (  # noqa: PLC0415
            GStreamerCompressionBackend,
            probe_hw_jpeg_pipeline,
        )
    except ImportError:
        return None

    if not probe_hw_jpeg_pipeline(codec):
        return None
    return GStreamerCompressionBackend()


def _is_image2pipe_fast_path(data: bytes) -> bool:
    return data[:8] == b"\x89PNG\r\n\x1a\n"


def _ffmpeg_can_pipe_image(data: bytes) -> bool:
    from mcap_codec_support.video.ffmpeg import probe_image_pipe_decode  # noqa: PLC0415

    return probe_image_pipe_decode(data)


def decode_image_to_rgb24(data: bytes) -> tuple[bytes, int, int]:
    """Decode a compressed image to ``(rgb24 bytes, width, height)``."""
    if data.startswith(b"\xff\xd8"):
        from mcap_codec_support.video.jpeg import decode_jpeg_to_rgb24  # noqa: PLC0415

        return decode_jpeg_to_rgb24(data)

    try:
        from PIL import Image, UnidentifiedImageError  # noqa: PLC0415
    except ImportError as exc:
        raise VideoEncoderError(
            "Pillow is required to decode this compressed image format. "
            "Install with: uv add 'mcap-codec-support[video]'"
        ) from exc

    try:
        with Image.open(io.BytesIO(data)) as image:
            # Pillow before 10.3 opens 16-bit ONGs as "I".
            if image.mode.startswith("I;16") or (image.mode, image.format) == ("I", "PNG"):
                # Pillow clips 16-bit values to 255 instead of scaling them.
                rgb = image.point(lambda value: value / 256).convert("L").convert("RGB")
            else:
                rgb = image.convert("RGB")
            return rgb.tobytes(), rgb.width, rgb.height
    except (OSError, UnidentifiedImageError) as exc:
        raise VideoEncoderError(f"Failed to decode compressed image with Pillow: {exc}") from exc


def prefetch_image_decodes(
    messages: Iterable[DecodedMessage],
    backend: VideoCompressionBackend,
    pool: ThreadPoolExecutor,
    prefetch: int = 8,
) -> Iterator[tuple[DecodedMessage, Future[Any] | None]]:
    """Wrap message iterator to decode compressed images in background threads."""
    buffer: deque[tuple[DecodedMessage, Future[Any] | None]] = deque()

    for msg in messages:
        schema_name = normalize_schema_name(msg.schema.name) if msg.schema else ""
        if schema_name in COMPRESSED_SCHEMAS:
            data = bytes(msg.decoded_message.data)
            future: Future[Any] | None = pool.submit(backend.decode_compressed, data)
        else:
            future = None
        buffer.append((msg, future))

        if len(buffer) > prefetch:
            yield buffer.popleft()

    while buffer:
        yield buffer.popleft()


def encode_raw_image_to_compressed(
    decoded_message: RawImageMessage,
    *,
    image_format: Literal["jpeg", "png"],
    jpeg_quality: int,
    scale: int | None,
) -> tuple[bytes, int, int]:
    """Encode a raw ROS Image message to a compressed still-image format using Pillow."""
    if image_format not in {"jpeg", "png"}:
        raise VideoEncoderError(f"Unsupported image format {image_format!r}")

    image = raw_image_to_pil(decoded_message)
    src_w, src_h = image.size
    if scale is not None:
        target_w, target_h = calculate_downscale_dimensions(src_w, src_h, scale)
    else:
        target_w, target_h = src_w, src_h

    target_w -= target_w % 2
    target_h -= target_h % 2
    if target_w < 2 or target_h < 2:
        raise VideoEncoderError(
            f"Source frame too small ({target_w}x{target_h}) for image encoding"
        )

    if target_w != src_w or target_h != src_h:
        image = image.resize((target_w, target_h), _PIL_BILINEAR)

    buf = io.BytesIO()
    if image_format == "jpeg":
        image.save(buf, format="JPEG", quality=jpeg_quality)
    else:
        image.save(buf, format="PNG")
    return buf.getvalue(), target_w, target_h


def encode_raw_image_to_jpeg(
    decoded_message: RawImageMessage, *, jpeg_quality: int, scale: int | None
) -> tuple[bytes, int, int]:
    """Encode a raw ROS Image message to JPEG using Pillow."""
    return encode_raw_image_to_compressed(
        decoded_message, image_format="jpeg", jpeg_quality=jpeg_quality, scale=scale
    )


def create_video_decompressor(
    video_format: str = "compressed",
    jpeg_quality: int = 90,
    *,
    mode: EncoderMode = EncoderMode.AUTO,
) -> VideoDecompressorProtocol:
    """Create a video decompressor.

    Only ffmpeg decodes video, so every *mode*, including ``GSTREAMER``, uses it.
    """
    del mode
    from mcap_codec_support.video.ffmpeg import FFmpegVideoDecompressor  # noqa: PLC0415

    return FFmpegVideoDecompressor(video_format=video_format, jpeg_quality=jpeg_quality)


def decode_video_keyframe(video_data: bytes, codec: str) -> DecompressedFrame | None:
    """Decode a single keyframe to JPEG, or return None if it gives no picture.

    Several times faster than a decompressor of its own for streams with B-frames, where
    ``decompress`` waits for a frame that only comes with the next packets.
    """
    from mcap_codec_support.video.ffmpeg import FFmpegVideoDecompressor  # noqa: PLC0415

    decompressor = FFmpegVideoDecompressor()
    try:
        return decompressor.decompress_keyframe(video_data, codec)
    finally:
        decompressor.close()
