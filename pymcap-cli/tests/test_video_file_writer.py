from __future__ import annotations

import json
import subprocess
from io import BytesIO
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest
from mcap_codec_support.video import (
    EncoderBackend,
    VideoCodec,
    VideoEncoderError,
)
from mcap_codec_support.video.common import CorruptImageError
from mcap_codec_support.video.ffmpeg import (
    check_encoder_cli,
    find_ffmpeg,
    find_ffprobe,
    frame_sync_args,
)
from PIL import Image
from pymcap_cli.exporters import video_exporter
from pymcap_cli.exporters import video_file_writer as video_file_writer_module
from pymcap_cli.exporters.video_exporter import _VideoTopicWriter
from pymcap_cli.exporters.video_file_writer import FFmpegMp4Encoder, VideoFileWriterSession

if TYPE_CHECKING:
    from pathlib import Path

needs_ffmpeg = pytest.mark.skipif(
    find_ffmpeg() is None or not check_encoder_cli("libx264"),
    reason="ffmpeg/libx264 not available",
)


def _raw_image(
    width: int, height: int, pixel: bytes, *, encoding: str = "rgb8", padding: int = 0
) -> SimpleNamespace:
    row = pixel * width + bytes(padding)
    return SimpleNamespace(
        width=width, height=height, encoding=encoding, step=len(row), data=row * height
    )


def _jpeg_image(width: int, height: int, color: tuple[int, int, int]) -> SimpleNamespace:
    buffer = BytesIO()
    Image.new("RGB", (width, height), color).save(buffer, format="JPEG", quality=95)
    return SimpleNamespace(format="jpeg", data=buffer.getvalue())


def _create_session(path: Path) -> VideoFileWriterSession:
    return VideoFileWriterSession(
        path, codec=VideoCodec.H264, encoder_backend=EncoderBackend.SOFTWARE, quality=18
    )


def _read_video(path: Path) -> tuple[int, int, list[float], list[tuple[int, int, int]]]:
    """Return width, height, frame times in seconds and the center pixel of each frame."""
    ffmpeg, ffprobe = find_ffmpeg(), find_ffprobe()
    assert ffmpeg is not None
    assert ffprobe is not None
    entries = "stream=width,height:frame=best_effort_timestamp_time"
    probe = json.loads(
        subprocess.run(
            [ffprobe, "-v", "error", "-show_entries", entries, "-of", "json", str(path)],
            capture_output=True,
            check=True,
        ).stdout
    )
    width, height = probe["streams"][0]["width"], probe["streams"][0]["height"]
    times = [float(frame["best_effort_timestamp_time"]) for frame in probe["frames"]]
    command = [ffmpeg, "-v", "error", "-i", str(path), *frame_sync_args(ffmpeg)]
    command += ["-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    pixels = subprocess.run(command, capture_output=True, check=True).stdout
    size = width * height * 3
    center = (height // 2 * width + width // 2) * 3
    colors = [
        (pixels[start + center], pixels[start + center + 1], pixels[start + center + 2])
        for start in range(0, len(pixels), size)
    ]
    return width, height, times, colors


def test_video_topic_writer_close_reraises_flush_failure(monkeypatch, tmp_path) -> None:
    class FailingSession:
        def __init__(self) -> None:
            self.closed = False

        def close(self) -> int:
            self.closed = True
            raise VideoEncoderError("ffmpeg failed")

    monkeypatch.setattr(
        video_exporter, "VideoFileWriterSession", lambda *_args, **_kwargs: FailingSession()
    )
    writer = _VideoTopicWriter(
        tmp_path / "bad.mp4",
        codec=VideoCodec.H264,
        encoder_backend=EncoderBackend.SOFTWARE,
        quality=28,
    )

    with pytest.raises(VideoEncoderError, match=r"Flush failed .*ffmpeg failed"):
        writer.close()


@needs_ffmpeg
def test_video_file_writer_keeps_uneven_message_times(tmp_path: Path) -> None:
    path = tmp_path / "out.mp4"
    writer = _create_session(path)
    start_ns = 1_700_000_000_123_456_789
    offsets_us = [0, 33_333, 40_001, 1_040_001, 1_073_000]

    for offset_us in offsets_us:
        message = _raw_image(64, 48, b"\x20\x80\xe0")
        writer.write_message(message, "sensor_msgs/Image", start_ns + offset_us * 1000)

    assert writer.close() == 5
    _, _, times, _ = _read_video(path)
    assert [time * 1e6 for time in times] == pytest.approx(offsets_us, abs=1.5)


@needs_ffmpeg
def test_video_file_writer_keeps_the_time_after_a_long_pause(tmp_path: Path) -> None:
    path = tmp_path / "out.mp4"
    writer = _create_session(path)
    for color, time_s in ((b"\x20\x20\x20", 0), (b"\xe0\xe0\xe0", 4500), (b"\0\0\0", 4501)):
        writer.write_message(_raw_image(64, 48, color), "sensor_msgs/Image", time_s * 10**9)

    assert writer.close() == 3
    _, _, times, colors = _read_video(path)
    # MP4 can't hold a frame for that long, so the first one is repeated.
    assert times == pytest.approx([0, 2000, 4000, 4500, 4501], abs=1e-5)
    assert [color[0] for color in colors] == pytest.approx([32, 32, 32, 224, 0], abs=6)


@needs_ffmpeg
def test_video_file_writer_rejects_a_pause_of_days(tmp_path: Path) -> None:
    writer = _create_session(tmp_path / "out.mp4")
    image = _raw_image(64, 48, b"\0\0\0")
    writer.write_message(image, "sensor_msgs/Image", 0)

    with pytest.raises(VideoEncoderError, match="50 hours apart"):
        writer.write_message(image, "sensor_msgs/Image", 50 * 3600 * 10**9)

    writer.close()


@needs_ffmpeg
def test_video_file_writer_separates_messages_with_the_same_time(tmp_path: Path) -> None:
    path = tmp_path / "out.mp4"
    writer = _create_session(path)
    for time_ns in (5_000_000, 5_000_000, 4_000_000, 38_000_000):
        writer.write_message(_raw_image(64, 48, b"\0\0\0"), "sensor_msgs/Image", time_ns)

    assert writer.close() == 4
    _, _, times, _ = _read_video(path)
    assert [time * 1e6 for time in times] == pytest.approx([0, 1, 2, 33_000], abs=0.5)


@needs_ffmpeg
@pytest.mark.parametrize(
    ("encoding", "pixel", "expected"),
    [
        ("rgb8", b"\x20\x80\xe0", (32, 128, 224)),
        ("bgr8", b"\xe0\x80\x20", (32, 128, 224)),
        ("mono8", b"\x80", (128, 128, 128)),
    ],
)
def test_video_file_writer_converts_padded_odd_sized_images(
    encoding: str, pixel: bytes, expected: tuple[int, int, int], tmp_path: Path
) -> None:
    path = tmp_path / "out.mp4"
    writer = _create_session(path)

    message = _raw_image(65, 49, pixel, encoding=encoding, padding=3)
    writer.write_message(message, "sensor_msgs/Image", 0)

    assert writer.close() == 1
    width, height, _, colors = _read_video(path)
    assert (width, height) == (64, 48)
    assert colors == [pytest.approx(expected, abs=6)]


@needs_ffmpeg
def test_video_file_writer_converts_images_that_differ_from_the_first(tmp_path: Path) -> None:
    path = tmp_path / "out.mp4"
    writer = _create_session(path)

    writer.write_message(
        _raw_image(64, 48, b"\xe0\x80\x20", encoding="bgr8"), "sensor_msgs/Image", 0
    )
    writer.write_message(_jpeg_image(128, 96, (200, 40, 40)), "sensor_msgs/CompressedImage", 10**8)
    writer.write_message(
        _raw_image(32, 24, b"\x5a", encoding="mono8"), "sensor_msgs/Image", 2 * 10**8
    )

    assert writer.close() == 3
    width, height, _, colors = _read_video(path)
    assert (width, height) == (64, 48)
    assert colors == [
        pytest.approx((32, 128, 224), abs=8),
        pytest.approx((200, 40, 40), abs=8),
        pytest.approx((90, 90, 90), abs=8),
    ]


def test_video_file_writer_rejects_damaged_jpeg(tmp_path: Path) -> None:
    message = _jpeg_image(64, 48, (200, 40, 40))
    message.data = message.data[:-2]

    with pytest.raises(CorruptImageError):
        _create_session(tmp_path / "out.mp4").write_message(
            message, "sensor_msgs/CompressedImage", 0
        )


def test_video_file_writer_rejects_other_schemas(tmp_path: Path) -> None:
    writer = _create_session(tmp_path / "out.mp4")

    with pytest.raises(VideoEncoderError, match="Unexpected image schema"):
        writer.write_message(_raw_image(2, 2, b"\0\0\0"), "std_msgs/String", 0)
    assert writer.close() == 0


@needs_ffmpeg
def test_video_file_writer_rejects_tiny_images(tmp_path: Path) -> None:
    with pytest.raises(VideoEncoderError, match="too small"):
        _create_session(tmp_path / "out.mp4").write_message(
            _raw_image(1, 4, b"\0\0\0"), "sensor_msgs/Image", 0
        )


def test_video_file_writer_reports_missing_ffmpeg(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(video_file_writer_module, "find_ffmpeg", lambda: None)

    with pytest.raises(VideoEncoderError, match="ffmpeg not found"):
        _create_session(tmp_path / "out.mp4").write_message(
            _raw_image(64, 48, b"\0\0\0"), "sensor_msgs/Image", 0
        )


@needs_ffmpeg
def test_video_file_writer_picks_an_encoder_that_works(monkeypatch, tmp_path: Path) -> None:
    probed: list[str] = []

    def probe(name: str) -> bool:
        probed.append(name)
        return name == "libx264"

    monkeypatch.setattr(video_file_writer_module, "probe_encoder_cli", probe)
    writer = VideoFileWriterSession(
        tmp_path / "out.mp4", codec=VideoCodec.H264, encoder_backend=EncoderBackend.AUTO, quality=28
    )

    writer.write_message(_raw_image(64, 48, b"\0\0\0"), "sensor_msgs/Image", 0)

    assert writer.close() == 1
    assert probed[-1] == "libx264"


@needs_ffmpeg
def test_ffmpeg_mp4_encoder_reports_a_failed_encode(tmp_path: Path) -> None:
    encoder = FFmpegMp4Encoder(
        tmp_path / "missing" / "out.mp4", width=64, height=48, codec_name="libx264"
    )

    encoder.write_frame(bytes(64 * 48 * 3), 0)
    with pytest.raises(VideoEncoderError, match="No such file"):
        encoder.close()
