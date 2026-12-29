"""Coverage for backend adapters and image transcoding helpers."""

import builtins
import importlib
import struct
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from types import SimpleNamespace

import mcap_codec_support.video.compression as compression
import mcap_codec_support.video.ffmpeg as ffmpeg
import mcap_codec_support.video.gstreamer as gstreamer
import pytest
from mcap_codec_support.video import EncoderMode
from mcap_codec_support.video.common import CorruptImageError, VideoEncoderError
from mcap_codec_support.video.schemas import COMPRESSED_SCHEMAS
from PIL import Image


def _jpeg_with_truncated_entropy() -> tuple[bytes, bytes]:
    pixels = bytes(
        (x * 17 + y * 29 + component * 41) % 256
        for y in range(64)
        for x in range(96)
        for component in range(3)
    )
    buffer = BytesIO()
    Image.frombytes("RGB", (96, 64), pixels).save(buffer, format="JPEG")
    jpeg = buffer.getvalue()
    scan = jpeg.index(b"\xff\xda")
    entropy_start = scan + 2 + int.from_bytes(jpeg[scan + 2 : scan + 4], "big")
    return jpeg, jpeg[: entropy_start + 4] + b"\xff\xd9"


@pytest.mark.parametrize("backend_name", ["ffmpeg", "gstreamer"])
def test_compression_backend_rejects_jpeg_with_valid_header_and_incomplete_pixels(
    backend_name: str,
) -> None:
    _jpeg, corrupt = _jpeg_with_truncated_entropy()
    backends = {
        "ffmpeg": compression._FfmpegCliCompressionBackend,
        "gstreamer": gstreamer.GStreamerCompressionBackend,
    }
    backend = backends[backend_name]()

    with pytest.raises(CorruptImageError):
        backend.decode_image(_message(corrupt), "sensor_msgs/CompressedImage")


@pytest.mark.parametrize("backend_name", ["ffmpeg", "gstreamer"])
def test_compression_backend_rejects_jpeg_with_bogus_comment_in_entropy(
    backend_name: str,
) -> None:
    jpeg, _corrupt = _jpeg_with_truncated_entropy()
    scan = jpeg.index(b"\xff\xda")
    entropy_start = scan + 2 + int.from_bytes(jpeg[scan + 2 : scan + 4], "big")
    offset = entropy_start + (len(jpeg) - 2 - entropy_start) // 2
    corrupt = jpeg[:offset] + b"\xff\xfe\xff\xff" + jpeg[offset + 4 :]
    assert len(corrupt) == len(jpeg)
    assert corrupt[:2] == b"\xff\xd8"
    assert corrupt[-2:] == b"\xff\xd9"
    backends = {
        "ffmpeg": compression._FfmpegCliCompressionBackend,
        "gstreamer": gstreamer.GStreamerCompressionBackend,
    }
    backend = backends[backend_name]()

    with pytest.raises(CorruptImageError):
        backend.decode_image(_message(corrupt), "sensor_msgs/CompressedImage")


@pytest.mark.parametrize("backend_name", ["ffmpeg", "gstreamer"])
@pytest.mark.parametrize("warm", [False, True])
@pytest.mark.parametrize("removed_table", [None, 0, 1])
def test_compression_backend_rejects_missing_jpeg_quantization_tables(
    backend_name: str, warm: bool, removed_table: int | None
) -> None:
    jpeg, _corrupt = _jpeg_with_truncated_entropy()
    parts = [jpeg[:2]]
    offset = 2
    while jpeg[offset : offset + 2] != b"\xff\xda":
        length = int.from_bytes(jpeg[offset + 2 : offset + 4], "big") + 2
        is_removed = jpeg[offset : offset + 2] == b"\xff\xdb" and (
            removed_table is None or jpeg[offset + 4] & 15 == removed_table
        )
        if not is_removed:
            parts.append(jpeg[offset : offset + length])
        offset += length
    corrupt = b"".join(parts) + jpeg[offset:]
    backends = {
        "ffmpeg": compression._FfmpegCliCompressionBackend,
        "gstreamer": gstreamer.GStreamerCompressionBackend,
    }
    backend = backends[backend_name]()
    if warm:
        backend.decode_image(_message(jpeg, topic="/CAM_BACK/image"), "sensor_msgs/CompressedImage")
    with pytest.raises(CorruptImageError, match="Quantization table"):
        backend.decode_image(_message(corrupt), "sensor_msgs/CompressedImage")


@pytest.mark.parametrize("backend_name", ["ffmpeg", "gstreamer"])
@pytest.mark.parametrize("image_format", ["jpeg", "JPG", "bgr8; jpeg compressed bgr8"])
def test_compression_backend_recognizes_declared_jpeg_with_damaged_start_marker(
    backend_name: str,
    image_format: str,
) -> None:
    jpeg, _corrupt = _jpeg_with_truncated_entropy()
    backends = {
        "ffmpeg": compression._FfmpegCliCompressionBackend,
        "gstreamer": gstreamer.GStreamerCompressionBackend,
    }
    backend = backends[backend_name]()
    message = _message(b"xx" + jpeg[2:], image_format=image_format)

    with pytest.raises(CorruptImageError, match="start or end marker"):
        backend.decode_image(message, "sensor_msgs/CompressedImage")


def test_ffmpeg_backend_pipes_jpegs_to_the_encoder_unchanged() -> None:
    jpeg, _corrupt = _jpeg_with_truncated_entropy()
    backend = compression._FfmpegCliCompressionBackend()

    assert backend.decode_image(_message(jpeg), "sensor_msgs/CompressedImage") == (jpeg, 96, 64)
    assert backend.get_pix_fmt("/camera") == ffmpeg.JPEG_INPUT


def test_ffmpeg_backend_decodes_jpegs_without_huffman_tables_itself() -> None:
    jpeg, _corrupt = _jpeg_with_truncated_entropy()
    parts = [jpeg[:2]]
    offset = 2
    while jpeg[offset : offset + 2] != b"\xff\xda":
        length = int.from_bytes(jpeg[offset + 2 : offset + 4], "big") + 2
        if jpeg[offset : offset + 2] != b"\xff\xc4":
            parts.append(jpeg[offset : offset + length])
        offset += length
    abbreviated = b"".join(parts) + jpeg[offset:]
    backend = compression._FfmpegCliCompressionBackend()

    pixels, width, height = backend.decode_image(
        _message(abbreviated), "sensor_msgs/CompressedImage"
    )

    # Pillow writes the standard tables, which a decoder must use when they are absent.
    assert pixels == Image.open(BytesIO(jpeg)).tobytes()
    assert (width, height) == (96, 64)
    assert backend.get_pix_fmt("/camera") == "rgb24"


def _message(
    data: bytes = b"image", *, topic: str = "/camera", image_format: str = ""
) -> SimpleNamespace:
    return SimpleNamespace(
        decoded_message=SimpleNamespace(data=data, format=image_format),
        channel=SimpleNamespace(topic=topic),
    )


def test_ffmpeg_backend_delegates_and_selects_compressed_decode_mode(monkeypatch) -> None:
    backend = compression._FfmpegCliCompressionBackend()
    monkeypatch.setattr(ffmpeg, "probe_encoder_cli", lambda name: name == "codec")
    monkeypatch.setattr(ffmpeg, "resolve_encoder", lambda codec: f"{codec}-encoder")
    monkeypatch.setattr(ffmpeg, "probe_image_dimensions", lambda _data: (8, 6))
    monkeypatch.setattr(ffmpeg, "probe_image_pipe_decode", lambda _data: False)
    monkeypatch.setattr(compression, "decode_image_to_rgb24", lambda _data: (b"rgb", 8, 6))

    assert backend.test_encoder("codec") is True
    assert backend.resolve_encoder("h264") == "h264-encoder"
    assert backend.decode_compressed(b"image") == (b"image", 8, 6)

    message = _message(b"not a jpeg")
    assert backend.decode_image(message, next(iter(COMPRESSED_SCHEMAS))) == (b"rgb", 8, 6)
    assert backend.get_pix_fmt("/camera") == "rgb24"

    monkeypatch.setattr(compression, "decode_image_to_rgb24", lambda _data: (b"unused", 8, 6))
    assert backend.decode_image(message, next(iter(COMPRESSED_SCHEMAS))) == (b"unused", 8, 6)


def test_ffmpeg_backend_uses_png_pipe_fast_path_and_reuses_it(monkeypatch) -> None:
    backend = compression._FfmpegCliCompressionBackend()
    monkeypatch.setattr(backend, "decode_compressed", lambda _data: (b"png", 2, 2))
    message = _message(b"\x89PNG\r\n\x1a\npng")
    schema = next(iter(COMPRESSED_SCHEMAS))

    assert backend.decode_image(message, schema) == (b"png", 2, 2)
    assert backend.get_pix_fmt("/camera") is None
    assert backend.decode_image(message, schema) == (b"png", 2, 2)


def test_ffmpeg_backend_raw_encoding_paths(monkeypatch) -> None:
    backend = compression._FfmpegCliCompressionBackend()
    buffer = SimpleNamespace(
        encoding="rgb8", step=6, row_bytes=6, height=1, width=2, data=b"abcdef"
    )
    monkeypatch.setattr(compression, "raw_image_to_buffer", lambda _: buffer)
    message = _message(b"raw", topic="/raw")
    assert backend.decode_image(message, "sensor_msgs/Image") == (b"abcdef", 2, 1)
    assert backend.get_pix_fmt("/raw") == "rgb24"

    buffer.encoding = "unsupported"
    message.decoded_message.encoding = "unsupported"
    with pytest.raises(VideoEncoderError, match="Unsupported image encoding"):
        backend.decode_image(message, "sensor_msgs/Image")


def test_ffmpeg_backend_create_encoder_passes_arguments(monkeypatch) -> None:
    captured = {}

    class FakeEncoder:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(ffmpeg, "FFmpegVideoEncoder", FakeEncoder)

    backend = compression._FfmpegCliCompressionBackend()
    backend.create_encoder(
        4,
        5,
        "libx264",
        28,
        input_pix_fmt="rgb24",
        scale=(2, 2),
        extra_args=("-preset", "slow"),
        is_low_latency=True,
    )
    assert captured["is_low_latency"] is True
    assert captured["input_pix_fmt"] == "rgb24"
    assert captured["scale"] == (2, 2)
    assert captured["extra_args"] == ("-preset", "slow")


def test_backend_selection_explicit_modes(monkeypatch) -> None:
    monkeypatch.setattr(compression, "_create_gstreamer_backend_if_healthy", lambda _: "gst")
    assert compression.create_video_compression_backend(
        EncoderMode.FFMPEG_CLI, "h264", do_video=True
    ).label == ("ffmpeg-cli")
    assert compression.create_video_compression_backend(
        EncoderMode.AUTO, "h264", do_video=False
    ).label == ("ffmpeg-cli")


def test_backend_selection_returns_healthy_gstreamer(monkeypatch) -> None:
    monkeypatch.setattr(compression, "_create_gstreamer_backend_if_healthy", lambda _: "gst")

    assert (
        compression.create_video_compression_backend(EncoderMode.AUTO, "h264", do_video=True)
        == "gst"
    )


def test_gstreamer_health_helper_handles_probe(monkeypatch) -> None:
    monkeypatch.setattr(gstreamer, "probe_hw_jpeg_pipeline", lambda codec: codec == "h264")
    assert compression._create_gstreamer_backend_if_healthy("vp9") is None
    assert compression._create_gstreamer_backend_if_healthy("h264") is not None


def test_gstreamer_health_helper_handles_missing_module(monkeypatch) -> None:
    original_import = builtins.__import__

    def block(name, *args, **kwargs):
        if name == "mcap_codec_support.video.gstreamer":
            raise ImportError("missing gstreamer")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", block)
    assert compression._create_gstreamer_backend_if_healthy("h264") is None


def test_is_image2pipe_fast_path() -> None:
    assert compression._is_image2pipe_fast_path(b"\x89PNG\r\n\x1a\npng") is True
    assert compression._is_image2pipe_fast_path(b"raw") is False


def test_decode_image_to_rgb24_handles_valid_and_invalid_images() -> None:
    image = Image.new("RGB", (2, 3), color=(1, 2, 3))

    encoded = BytesIO()
    image.save(encoded, format="PNG")
    rgb, width, height = compression.decode_image_to_rgb24(encoded.getvalue())
    assert (rgb, width, height) == (bytes((1, 2, 3)) * 6, 2, 3)

    with pytest.raises(VideoEncoderError, match="Failed to decode compressed image"):
        compression.decode_image_to_rgb24(b"invalid")


def test_decode_image_to_rgb24_scales_16_bit_png() -> None:
    encoded = BytesIO()
    Image.frombytes("I;16", (2, 1), (0x8000).to_bytes(2, "little") + b"\xff\xff").save(
        encoded, format="PNG"
    )

    assert compression.decode_image_to_rgb24(encoded.getvalue()) == (
        bytes((128, 128, 128, 255, 255, 255)),
        2,
        1,
    )


def test_decode_image_to_rgb24_scales_16_bit_png_of_older_pillow(monkeypatch) -> None:
    image = Image.frombytes("I", (2, 1), struct.pack("<ii", 0x8000, 0xFFFF))
    image.format = "PNG"
    monkeypatch.setattr(Image, "open", lambda _stream: image)

    assert compression.decode_image_to_rgb24(b"png") == (bytes((128,) * 3 + (255,) * 3), 2, 1)


def test_decode_image_to_rgb24_rejects_damaged_jpeg() -> None:
    jpeg, corrupt = _jpeg_with_truncated_entropy()

    assert compression.decode_image_to_rgb24(jpeg)[1:] == (96, 64)
    with pytest.raises(CorruptImageError):
        compression.decode_image_to_rgb24(corrupt)


def test_decode_image_to_rgb24_reports_missing_pillow(monkeypatch) -> None:
    original_import = builtins.__import__

    def block(name, *args, **kwargs):
        if name == "PIL":
            raise ImportError("missing pillow")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", block)
    with pytest.raises(VideoEncoderError, match="Pillow is required"):
        compression.decode_image_to_rgb24(b"image")


def test_prefetch_image_decodes_only_compressed_schemas() -> None:
    compressed_schema = SimpleNamespace(name="sensor_msgs/CompressedImage")
    raw_schema = SimpleNamespace(name="sensor_msgs/Image")
    messages = [
        SimpleNamespace(schema=compressed_schema, decoded_message=SimpleNamespace(data=b"a")),
        SimpleNamespace(schema=raw_schema, decoded_message=SimpleNamespace(data=b"b")),
        SimpleNamespace(schema=None, decoded_message=SimpleNamespace(data=b"c")),
    ]

    class Backend:
        def decode_compressed(self, data: bytes):
            return data, 1, 1

    with ThreadPoolExecutor(max_workers=1) as pool:
        result = list(compression.prefetch_image_decodes(messages, Backend(), pool, prefetch=1))

    assert [msg.decoded_message.data for msg, _ in result] == [b"a", b"b", b"c"]
    assert result[0][1] is not None
    assert result[1][1] is None
    assert result[2][1] is None
    assert result[0][1].result() == (b"a", 1, 1)


@pytest.mark.parametrize("image_format", ["jpeg", "png"])
def test_encode_raw_image_to_compressed_supports_jpeg_and_png(image_format: str) -> None:
    message = SimpleNamespace(width=3, height=2, encoding="rgb8", step=9, data=bytes(18))

    data, width, height = compression.encode_raw_image_to_compressed(
        message, image_format=image_format, jpeg_quality=80, scale=None
    )

    assert (width, height) == (2, 2)
    assert data


def test_encode_raw_image_to_compressed_scales_and_jpeg_alias() -> None:
    message = SimpleNamespace(width=8, height=4, encoding="rgb8", step=24, data=bytes(96))

    data, width, height = compression.encode_raw_image_to_jpeg(message, jpeg_quality=80, scale=4)

    assert data[:2] == b"\xff\xd8"
    assert (width, height) == (4, 2)


def test_encode_raw_image_to_compressed_rejects_tiny_frames() -> None:
    message = SimpleNamespace(width=1, height=2, encoding="mono8", step=1, data=bytes(2))

    with pytest.raises(VideoEncoderError, match="Source frame too small"):
        compression.encode_raw_image_to_compressed(
            message, image_format="jpeg", jpeg_quality=80, scale=None
        )


@pytest.mark.parametrize("mode", list(EncoderMode))
def test_create_video_decompressor_uses_ffmpeg_for_every_mode(mode: EncoderMode) -> None:
    decoder = compression.create_video_decompressor(mode=mode)

    assert isinstance(decoder, ffmpeg.FFmpegVideoDecompressor)


def test_compression_module_handles_missing_pillow_resampling(monkeypatch) -> None:
    original_import = builtins.__import__

    def block(name, *args, **kwargs):
        if name == "PIL.Image":
            raise ImportError("missing pillow")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", block)
    importlib.reload(compression)
    assert compression._PIL_BILINEAR is None
    monkeypatch.setattr(builtins, "__import__", original_import)
    importlib.reload(compression)
