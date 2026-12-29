"""Regression tests for backend-independent image layout handling."""

from queue import Empty
from types import SimpleNamespace

import pytest
from mcap_codec_support.video.compression import _FfmpegCliCompressionBackend
from mcap_codec_support.video.ffmpeg import FFmpegVideoDecompressor
from mcap_codec_support.video.gstreamer import GStreamerCompressionBackend


@pytest.mark.parametrize(
    "backend_factory",
    [_FfmpegCliCompressionBackend, GStreamerCompressionBackend],
    ids=["ffmpeg-cli", "gstreamer"],
)
def test_backends_remove_ros_row_padding_before_raw_encode(backend_factory) -> None:
    row_bytes = b"abcdef"
    padded_rows = row_bytes + b"XX" + b"ghijkl" + b"YY"
    message = SimpleNamespace(
        decoded_message=SimpleNamespace(
            data=padded_rows,
            width=2,
            height=2,
            encoding="rgb8",
            step=8,
        ),
        channel=SimpleNamespace(topic="/camera/image"),
    )

    backend = backend_factory()
    data, width, height = backend.decode_image(message, "sensor_msgs/Image")

    assert (width, height) == (2, 2)
    assert data == row_bytes + b"ghijkl"
    assert backend.get_pix_fmt("/camera/image") == "rgb24"


def test_ffmpeg_decompressor_restarts_when_codec_changes(monkeypatch) -> None:
    created: list[str] = []

    class FakeStdin:
        closed = False

        def write(self, data: bytes) -> None:
            pass

        def flush(self) -> None:
            pass

        def close(self) -> None:
            self.closed = True

    class FakeProcess:
        stdin = FakeStdin()

        def wait(self, timeout: float) -> None:
            pass

    decompressor = FFmpegVideoDecompressor()

    def start(codec: str) -> None:
        created.append(codec)
        decompressor._process = FakeProcess()

    monkeypatch.setattr(decompressor, "_start_process", start)

    def no_frame(*, timeout: float):
        del timeout
        raise Empty

    monkeypatch.setattr(decompressor._output_queue, "get", no_frame)

    decompressor.decompress(b"\0\0\1\x67\x42\0\0\1\x65\x88", "h264")
    decompressor.decompress(b"vp9 packet", "vp9")

    assert created == ["h264", "vp9"]


def test_ffmpeg_decompressor_flush_resets_process_for_reuse() -> None:
    class FakeStdin:
        closed = False

        def close(self) -> None:
            self.closed = True

    class FakeProcess:
        stdin = FakeStdin()

        def wait(self, timeout: float) -> None:
            pass

    decompressor = FFmpegVideoDecompressor()
    decompressor._process = FakeProcess()
    decompressor._codec_family = "h264"
    decompressor._output_queue.put(None)

    assert decompressor.flush() == []
    assert decompressor._process is None
