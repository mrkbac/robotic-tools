"""Hermetic tests for FFmpeg CLI helpers and process lifecycles."""

import subprocess
import sys
import tempfile
from io import BytesIO
from queue import Empty, Queue
from types import SimpleNamespace
from typing import IO

import mcap_codec_support.video.ffmpeg as ffmpeg
import portable_ffmpeg
import pytest
from mcap_codec_support.video.common import PROBE_JPEG, DecompressedFrame, VideoEncoderError
from mcap_codec_support.video.compression import decode_video_keyframe
from PIL import Image

needs_ffmpeg = pytest.mark.skipif(ffmpeg.find_ffmpeg() is None, reason="ffmpeg not available")


def test_ffmpeg_encoder_reports_closed_stdin_instead_of_value_error() -> None:
    class ClosedStdin:
        closed = True

        def write(self, _data: bytes) -> None:
            raise ValueError("I/O operation on closed file")

        def flush(self) -> None:
            raise ValueError("I/O operation on closed file")

    class Process:
        stdin = ClosedStdin()

    encoder = ffmpeg.FFmpegVideoEncoder.__new__(ffmpeg.FFmpegVideoEncoder)
    encoder._process = Process()
    encoder._stderr_lines = []
    encoder._output_queue = Queue()
    encoder._is_jpeg_input = False

    with pytest.raises(VideoEncoderError, match="ffmpeg process died unexpectedly"):
        encoder.encode(b"frame")


def test_check_encoder_cli_handles_missing_binary_and_errors(monkeypatch) -> None:
    monkeypatch.setattr(ffmpeg, "find_ffmpeg", lambda: None)
    assert ffmpeg.check_encoder_cli("libx264") is False

    monkeypatch.setattr(ffmpeg, "find_ffmpeg", lambda: "/usr/bin/ffmpeg")
    monkeypatch.setattr(
        ffmpeg.subprocess,
        "run",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(subprocess.TimeoutExpired("ffmpeg", 5)),
    )
    assert ffmpeg.check_encoder_cli("libx264") is False


def test_check_encoder_cli_parses_encoder_listing(monkeypatch) -> None:
    monkeypatch.setattr(ffmpeg, "find_ffmpeg", lambda: "/usr/bin/ffmpeg")
    monkeypatch.setattr(
        ffmpeg.subprocess,
        "run",
        lambda args, **_kwargs: subprocess.CompletedProcess(args, 0, " V....D libx264 H.264\n", ""),
    )

    assert ffmpeg.check_encoder_cli("libx264") is True
    assert ffmpeg.check_encoder_cli("nope") is False


@pytest.mark.parametrize("error", [subprocess.TimeoutExpired("ffmpeg", 5), OSError("no ffmpeg")])
def test_probe_encoder_cli_handles_probe_errors(monkeypatch, error) -> None:
    monkeypatch.setattr(ffmpeg, "find_ffmpeg", lambda: "/usr/bin/ffmpeg")
    monkeypatch.setattr(ffmpeg, "check_encoder_cli", lambda _name: True)
    monkeypatch.setattr(
        ffmpeg.subprocess,
        "run",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(error),
    )
    ffmpeg.probe_encoder_cli.cache_clear()
    try:
        assert ffmpeg.probe_encoder_cli("libx264") is False
    finally:
        ffmpeg.probe_encoder_cli.cache_clear()


def test_resolve_encoder_requires_ffmpeg_and_wraps_value_error(monkeypatch) -> None:
    monkeypatch.setattr(ffmpeg, "find_ffmpeg", lambda: None)
    with pytest.raises(VideoEncoderError, match="ffmpeg not found"):
        ffmpeg.resolve_encoder("h264")

    monkeypatch.setattr(ffmpeg, "find_ffmpeg", lambda: "/usr/bin/ffmpeg")
    monkeypatch.setattr(
        ffmpeg,
        "_resolve_encoder",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(ValueError("bad")),
    )
    with pytest.raises(VideoEncoderError, match="bad"):
        ffmpeg.resolve_encoder("h264")


def test_hw_mjpeg_candidates_skip_cuvid_on_jetson(monkeypatch) -> None:
    monkeypatch.setattr(ffmpeg, "_HW_MJPEG_DECODERS", {"Linux": ("mjpeg_cuvid", "mjpeg_qsv")})
    monkeypatch.setattr(ffmpeg.platform, "system", lambda: "Linux")
    monkeypatch.setattr(ffmpeg, "Path", lambda _path: SimpleNamespace(exists=lambda: True))

    assert ffmpeg._hw_mjpeg_candidates() == ("mjpeg_qsv",)


def test_check_decoder_cli_handles_missing_binary_and_errors(monkeypatch) -> None:
    monkeypatch.setattr(ffmpeg, "find_ffmpeg", lambda: None)
    assert ffmpeg.check_decoder_cli("mjpeg") is False

    monkeypatch.setattr(ffmpeg, "find_ffmpeg", lambda: "/usr/bin/ffmpeg")
    monkeypatch.setattr(
        ffmpeg.subprocess,
        "run",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("failed")),
    )
    assert ffmpeg.check_decoder_cli("mjpeg") is False


def test_check_decoder_cli_parses_decoder_listing(monkeypatch) -> None:
    monkeypatch.setattr(ffmpeg, "find_ffmpeg", lambda: "/usr/bin/ffmpeg")
    monkeypatch.setattr(
        ffmpeg.subprocess,
        "run",
        lambda *_args, **_kwargs: subprocess.CompletedProcess(
            [],
            0,
            " V..... mjpeg Motion JPEG\n V..... h264 H.264\n",
            "",
        ),
    )

    assert ffmpeg.check_decoder_cli("mjpeg") is True
    assert ffmpeg.check_decoder_cli("vp9") is False


def test_probe_hw_mjpeg_decoder_handles_failures_and_success(monkeypatch) -> None:
    monkeypatch.setattr(ffmpeg, "find_ffmpeg", lambda: "/usr/bin/ffmpeg")
    monkeypatch.setattr(ffmpeg, "_hw_mjpeg_candidates", lambda: ("first", "second"))
    monkeypatch.setattr(ffmpeg, "check_decoder_cli", lambda _name: True)
    calls = []

    def run(args, **kwargs):
        calls.append((args, kwargs))
        if args[args.index("-c:v") + 1] == "first":
            raise subprocess.TimeoutExpired("ffmpeg", 2)
        return subprocess.CompletedProcess(args, 0, b"", b"")

    monkeypatch.setattr(ffmpeg.subprocess, "run", run)
    ffmpeg.probe_hw_mjpeg_decoder.cache_clear()
    try:
        assert ffmpeg.probe_hw_mjpeg_decoder() == "second"
        assert len(calls) == 2
        assert calls[1][1]["input"] == ffmpeg.HW_PROBE_JPEG
    finally:
        ffmpeg.probe_hw_mjpeg_decoder.cache_clear()


def test_probe_hw_mjpeg_decoder_skips_unlisted_candidates(monkeypatch) -> None:
    monkeypatch.setattr(ffmpeg, "find_ffmpeg", lambda: "/usr/bin/ffmpeg")
    monkeypatch.setattr(ffmpeg, "_hw_mjpeg_candidates", lambda: ("missing", "working"))
    monkeypatch.setattr(ffmpeg, "check_decoder_cli", lambda name: name == "working")
    monkeypatch.setattr(
        ffmpeg.subprocess,
        "run",
        lambda args, **_kwargs: subprocess.CompletedProcess(args, 0, b"", b""),
    )
    ffmpeg.probe_hw_mjpeg_decoder.cache_clear()
    try:
        assert ffmpeg.probe_hw_mjpeg_decoder() == "working"
    finally:
        ffmpeg.probe_hw_mjpeg_decoder.cache_clear()


def test_probe_hw_mjpeg_decoder_returns_none_when_binary_missing(monkeypatch) -> None:
    monkeypatch.setattr(ffmpeg, "find_ffmpeg", lambda: None)
    ffmpeg.probe_hw_mjpeg_decoder.cache_clear()
    try:
        assert ffmpeg.probe_hw_mjpeg_decoder() is None
    finally:
        ffmpeg.probe_hw_mjpeg_decoder.cache_clear()


def test_probe_hw_mjpeg_decoder_returns_none_when_all_candidates_fail(monkeypatch) -> None:
    monkeypatch.setattr(ffmpeg, "find_ffmpeg", lambda: "/usr/bin/ffmpeg")
    monkeypatch.setattr(ffmpeg, "_hw_mjpeg_candidates", lambda: ("broken",))
    monkeypatch.setattr(ffmpeg, "check_decoder_cli", lambda _name: True)
    monkeypatch.setattr(
        ffmpeg.subprocess,
        "run",
        lambda args, **_kwargs: subprocess.CompletedProcess(args, 1, b"", b"failed"),
    )
    ffmpeg.probe_hw_mjpeg_decoder.cache_clear()
    try:
        assert ffmpeg.probe_hw_mjpeg_decoder() is None
    finally:
        ffmpeg.probe_hw_mjpeg_decoder.cache_clear()


def test_frame_sync_args_falls_back_on_subprocess_error(monkeypatch) -> None:
    monkeypatch.setattr(
        ffmpeg.subprocess,
        "run",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("failed")),
    )
    ffmpeg.frame_sync_args.cache_clear()
    try:
        assert ffmpeg.frame_sync_args("ffmpeg") == ["-vsync", "0"]
    finally:
        ffmpeg.frame_sync_args.cache_clear()


def test_codec_helpers_and_output_arguments(monkeypatch) -> None:
    assert ffmpeg._codec_family("h264_nvenc") == "h264"
    assert ffmpeg._codec_family("hevc") == "h265"
    assert ffmpeg._codec_family("libvpx-vp9") == "vp9"
    assert ffmpeg._codec_family("libaom-av1") == "av1"
    assert ffmpeg._codec_family("unknown") == "h264"
    monkeypatch.setattr(ffmpeg, "frame_sync_args", lambda _: [])

    args = ffmpeg._build_output_args("ffmpeg", "h264", "libx264", 12, {"crf": "28"}, 123)
    assert args[-7:] == ["-b:v", "123", "-crf", "28", "-f", "avi", "pipe:1"]


def test_require_ffmpeg(monkeypatch) -> None:
    monkeypatch.setattr(ffmpeg, "find_ffmpeg", lambda: None)
    with pytest.raises(VideoEncoderError, match="ffmpeg not found"):
        ffmpeg._require_ffmpeg()
    monkeypatch.setattr(ffmpeg, "find_ffmpeg", lambda: "/usr/bin/ffmpeg")
    assert ffmpeg._require_ffmpeg() == "/usr/bin/ffmpeg"


def test_image_dimension_and_ffprobe_helpers(monkeypatch) -> None:
    png = b"\x89PNG" + bytes(12) + (7).to_bytes(4, "big") + (5).to_bytes(4, "big")
    assert ffmpeg.probe_image_dimensions(png) == (7, 5)
    assert ffmpeg.parse_jpeg_dimensions(b"not jpeg") is None

    monkeypatch.setattr(ffmpeg, "find_ffprobe", lambda: "/usr/bin/ffprobe")
    monkeypatch.setattr(
        ffmpeg.subprocess,
        "run",
        lambda args, **_kwargs: subprocess.CompletedProcess(args, 0, b"11,9\n", b""),
    )
    assert ffmpeg.probe_image_dimensions(b"unknown") == (11, 9)

    assert ffmpeg.parse_jpeg_dimensions(b"\xff\xd8" + bytes(10)) is None
    assert ffmpeg.parse_jpeg_dimensions(b"\xff\xd8\xff\xd9" + bytes(8)) is None


def test_image_probe_errors_are_reported(monkeypatch) -> None:
    monkeypatch.setattr(ffmpeg, "find_ffprobe", lambda: None)
    with pytest.raises(VideoEncoderError, match="ffprobe not found"):
        ffmpeg.probe_image_dimensions(b"unknown")

    monkeypatch.setattr(ffmpeg, "find_ffprobe", lambda: "/usr/bin/ffprobe")
    monkeypatch.setattr(
        ffmpeg.subprocess,
        "run",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(subprocess.TimeoutExpired("ffprobe", 10)),
    )
    with pytest.raises(VideoEncoderError, match="Cannot determine"):
        ffmpeg.probe_image_dimensions(b"unknown")


def test_probe_image_pipe_decode_handles_missing_binary_and_errors(monkeypatch) -> None:
    monkeypatch.setattr(ffmpeg, "find_ffmpeg", lambda: None)
    assert ffmpeg.probe_image_pipe_decode(b"image") is False
    monkeypatch.setattr(ffmpeg, "find_ffmpeg", lambda: "/usr/bin/ffmpeg")
    monkeypatch.setattr(
        ffmpeg.subprocess,
        "run",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("failed")),
    )
    assert ffmpeg.probe_image_pipe_decode(b"image") is False

    monkeypatch.setattr(
        ffmpeg.subprocess,
        "run",
        lambda args, **_kwargs: subprocess.CompletedProcess(args, 0, b"", b""),
    )
    assert ffmpeg.probe_image_pipe_decode(b"image") is True


class _FakeThread:
    def __init__(self, target, daemon: bool) -> None:
        self.target = target
        self.daemon = daemon

    def start(self) -> None:
        pass

    def join(self, timeout: float) -> None:
        pass

    def is_alive(self) -> bool:
        return False


class _FakeStdin:
    def __init__(self) -> None:
        self.closed = False
        self.writes: list[bytes] = []

    def write(self, data: bytes) -> None:
        self.writes.append(data)

    def flush(self) -> None:
        pass

    def close(self) -> None:
        self.closed = True


class _FakePipe:
    def __init__(self, lines: list[bytes] | None = None) -> None:
        self.lines = lines or []

    def __iter__(self):
        return iter(self.lines)

    def read(self, _size: int = -1) -> bytes:
        return b""

    def fileno(self) -> int:
        return 42


class _FakeProcess:
    def __init__(self, *, returncode: int = 0) -> None:
        self.stdin = _FakeStdin()
        self.stdout = _FakePipe()
        self.stderr = _FakePipe()
        self.returncode = returncode
        self.waited = False
        self.killed = False

    def wait(self, timeout: float) -> None:
        del timeout
        self.waited = True

    def poll(self):
        return self.returncode

    def kill(self) -> None:
        self.killed = True


def test_ffmpeg_encoder_builds_raw_and_image_pipe_commands(monkeypatch) -> None:
    processes: list[_FakeProcess] = []
    commands: list[list[str]] = []

    def popen(command, **_kwargs):
        commands.append(command)
        process = _FakeProcess()
        processes.append(process)
        return process

    monkeypatch.setattr(ffmpeg, "find_ffmpeg", lambda: "/usr/bin/ffmpeg")
    monkeypatch.setattr(ffmpeg.subprocess, "Popen", popen)
    monkeypatch.setattr(ffmpeg.threading, "Thread", _FakeThread)
    monkeypatch.setattr(ffmpeg, "frame_sync_args", lambda _: [])

    raw = ffmpeg.FFmpegVideoEncoder(16, 8, "libx264", input_pix_fmt="rgb24", scale=(8, 4))
    image = ffmpeg.FFmpegVideoEncoder(16, 8, "libx264", decode_codec="mjpeg")
    try:
        assert "rawvideo" in commands[0]
        assert commands[0][commands[0].index("-vf") : commands[0].index("-vf") + 2] == [
            "-vf",
            "scale=8:4",
        ]
        assert "image2pipe" in commands[1]
        assert commands[1][commands[1].index("-c:v") + 1] == "mjpeg"
    finally:
        raw.close()
        image.close()


def test_ffmpeg_encoder_uses_cuda_range_pipeline_for_nvenc(monkeypatch) -> None:
    commands: list[list[str]] = []

    def popen(command, **_kwargs):
        commands.append(command)
        return _FakeProcess()

    monkeypatch.setattr(ffmpeg, "find_ffmpeg", lambda: "/usr/bin/ffmpeg")
    monkeypatch.setattr(ffmpeg.subprocess, "Popen", popen)
    monkeypatch.setattr(ffmpeg.threading, "Thread", _FakeThread)
    monkeypatch.setattr(ffmpeg, "frame_sync_args", lambda _: [])

    encoder = ffmpeg.FFmpegVideoEncoder(
        16,
        8,
        "hevc_nvenc",
        decode_codec="mjpeg_cuvid",
        scale=(8, 4),
    )
    try:
        command = commands[0]
        assert command[command.index("-hwaccel") : command.index("-hwaccel") + 4] == [
            "-hwaccel",
            "cuda",
            "-hwaccel_output_format",
            "cuda",
        ]
        assert command[command.index("-vf") : command.index("-vf") + 2] == [
            "-vf",
            "scale_cuda=w=8:h=4,colorspace_cuda=range=tv",
        ]

        output_pix_fmt = command.index("-pix_fmt", command.index("hevc_nvenc"))
        assert command[output_pix_fmt : output_pix_fmt + 2] == ["-pix_fmt", "cuda"]
        assert command[command.index("-color_range") : command.index("-color_range") + 2] == [
            "-color_range",
            "tv",
        ]
        assert command[command.index("-colorspace") : command.index("-colorspace") + 2] == [
            "-colorspace",
            "bt470bg",
        ]
    finally:
        encoder.close()


@pytest.mark.parametrize(
    ("codec_name", "decode_codec", "input_pix_fmt"),
    [
        ("libx264", "mjpeg_cuvid", None),
        ("h264_nvenc", "mjpeg_cuvid", None),
        ("hevc_nvenc", "mjpeg", None),
        ("hevc_nvenc", None, "rgb24"),
    ],
)
def test_ffmpeg_encoder_keeps_cuda_path_narrow(
    monkeypatch,
    codec_name: str,
    decode_codec: str | None,
    input_pix_fmt: str | None,
) -> None:
    commands: list[list[str]] = []

    def popen(command, **_kwargs):
        commands.append(command)
        return _FakeProcess()

    monkeypatch.setattr(ffmpeg, "find_ffmpeg", lambda: "/usr/bin/ffmpeg")
    monkeypatch.setattr(ffmpeg.subprocess, "Popen", popen)
    monkeypatch.setattr(ffmpeg.threading, "Thread", _FakeThread)
    monkeypatch.setattr(ffmpeg, "frame_sync_args", lambda _: [])

    encoder = ffmpeg.FFmpegVideoEncoder(
        16,
        8,
        codec_name,
        decode_codec=decode_codec,
        input_pix_fmt=input_pix_fmt,
    )
    try:
        command = commands[0]
        assert "-hwaccel" not in command
        assert "colorspace_cuda=range=tv" not in command
        output_pix_fmt = command.index("-pix_fmt", command.index(codec_name))
        assert command[output_pix_fmt : output_pix_fmt + 2] == ["-pix_fmt", "yuv420p"]
        assert "-color_range" not in command
        assert "-colorspace" not in command
    finally:
        encoder.close()


def test_ffmpeg_encoder_reports_popen_error(monkeypatch) -> None:
    monkeypatch.setattr(ffmpeg, "find_ffmpeg", lambda: "/usr/bin/ffmpeg")
    monkeypatch.setattr(ffmpeg, "frame_sync_args", lambda _: [])
    monkeypatch.setattr(
        ffmpeg.subprocess,
        "Popen",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("cannot start")),
    )

    with pytest.raises(VideoEncoderError, match="Failed to start ffmpeg"):
        ffmpeg.FFmpegVideoEncoder(16, 8, "libx264")


def test_ffmpeg_encoder_reads_stdout_and_stderr(monkeypatch) -> None:
    encoder = ffmpeg.FFmpegVideoEncoder.__new__(ffmpeg.FFmpegVideoEncoder)
    process = _FakeProcess()
    encoder._process = process
    encoder._output_queue = Queue()
    encoder._stderr_lines = []

    class Parser:
        def feed(self, data: bytes):
            assert data == b"chunk"
            return [b"au"]

        def flush_list(self):
            return [b"tail"]

    encoder._parser = Parser()
    reads = iter([b"chunk", b""])
    monkeypatch.setattr(ffmpeg.os, "read", lambda _fd, _size: next(reads))
    process.stdout = _FakePipe()
    process.stderr = _FakePipe([b"warning\n"])

    encoder._read_stdout()
    encoder._read_stderr()

    assert encoder._output_queue.get_nowait() == b"au"
    assert encoder._output_queue.get_nowait() == b"tail"
    assert encoder._output_queue.get_nowait() is None
    assert encoder._stderr_lines == ["warning"]


def test_ffmpeg_encoder_read_stdout_handles_missing_pipe_and_oserror(monkeypatch) -> None:
    encoder = ffmpeg.FFmpegVideoEncoder.__new__(ffmpeg.FFmpegVideoEncoder)
    encoder._process = SimpleNamespace(stdout=None)
    encoder._output_queue = Queue()
    encoder._read_stdout()

    process = _FakeProcess()
    encoder._process = process
    encoder._parser = SimpleNamespace(feed=lambda _data: [], flush_list=list)
    monkeypatch.setattr(
        ffmpeg.os,
        "read",
        lambda *_args: (_ for _ in ()).throw(OSError("closed")),
    )
    encoder._read_stdout()
    assert encoder._output_queue.get_nowait() is None


def test_ffmpeg_encoder_read_stderr_handles_missing_pipe() -> None:
    encoder = ffmpeg.FFmpegVideoEncoder.__new__(ffmpeg.FFmpegVideoEncoder)
    encoder._process = SimpleNamespace(stderr=None)
    encoder._stderr_lines = []
    encoder._read_stderr()
    assert encoder._stderr_lines == []


def test_ffmpeg_encoder_encode_and_flush_error_paths() -> None:
    encoder = ffmpeg.FFmpegVideoEncoder.__new__(ffmpeg.FFmpegVideoEncoder)
    process = _FakeProcess()
    encoder._process = process
    encoder._stderr_lines = ["last error"]
    encoder._output_queue = Queue()
    encoder._is_jpeg_input = False
    encoder._frame_wait = None

    assert encoder.encode(b"frame") is None
    encoder._output_queue.put(b"au")
    assert encoder.encode(b"frame") == b"au"
    encoder._output_queue.put(None)
    with pytest.raises(VideoEncoderError, match="exited prematurely"):
        encoder.encode(b"frame")

    encoder._process.stdin = None
    with pytest.raises(VideoEncoderError, match="stdin is not available"):
        encoder.encode(b"frame")

    process = _FakeProcess(returncode=0)
    encoder._process = process
    encoder._output_queue = Queue()
    encoder._stdout_thread = _FakeThread(lambda: None, True)
    encoder._stderr_thread = _FakeThread(lambda: None, True)
    encoder._output_queue.put(b"tail")
    encoder._output_queue.put(None)
    assert encoder.flush_packets() == [b"tail"]

    process = _FakeProcess(returncode=1)
    encoder._process = process
    encoder._output_queue = Queue()
    encoder._stdout_thread = _FakeThread(lambda: None, True)
    encoder._stderr_thread = _FakeThread(lambda: None, True)
    with pytest.raises(VideoEncoderError, match="exited with code 1"):
        encoder.flush_packets()


def test_ffmpeg_encoder_close_is_idempotent() -> None:
    encoder = ffmpeg.FFmpegVideoEncoder.__new__(ffmpeg.FFmpegVideoEncoder)
    process = _FakeProcess(returncode=None)
    encoder._process = process

    encoder.close()
    encoder.close()
    assert process.killed is True


@pytest.mark.parametrize("failure", ["reader_timeout", "missing_eof", "process_timeout"])
def test_ffmpeg_encoder_flush_rejects_incomplete_output(failure, monkeypatch) -> None:
    encoder = ffmpeg.FFmpegVideoEncoder.__new__(ffmpeg.FFmpegVideoEncoder)
    encoder._process = _FakeProcess()
    encoder._stderr_lines = []
    encoder._stdout_thread = _FakeThread(lambda: None, True)
    encoder._stderr_thread = _FakeThread(lambda: None, True)
    encoder._output_queue = Queue()
    encoder._output_queue.put(b"tail")
    if failure != "missing_eof":
        encoder._output_queue.put(None)
    if failure == "reader_timeout":
        monkeypatch.setattr(encoder._stdout_thread, "is_alive", lambda: True)
    elif failure == "process_timeout":

        def timeout(*_args, **_kwargs):
            raise subprocess.TimeoutExpired("ffmpeg", 10)

        monkeypatch.setattr(encoder._process, "wait", timeout)

    with pytest.raises(VideoEncoderError):
        encoder.flush_packets()


def test_ffmpeg_decompressor_reports_dead_process_pipe() -> None:
    class DeadStdin:
        closed = False

        def write(self, _data: bytes) -> None:
            raise BrokenPipeError("decoder exited")

        def flush(self) -> None:
            pass

    decompressor = ffmpeg.FFmpegVideoDecompressor()
    decompressor._process = SimpleNamespace(stdin=DeadStdin())
    decompressor._codec_family = "h264"

    with pytest.raises(VideoEncoderError, match="ffmpeg decoder process died"):
        decompressor.decompress(b"packet", "h264")


class _ChunkPipe:
    def __init__(self, chunks: list[bytes]) -> None:
        self.chunks = list(chunks)

    def read(self, _size: int = -1) -> bytes:
        return self.chunks.pop(0) if self.chunks else b""

    def __iter__(self):
        return iter(self.chunks)


def test_ffmpeg_decompressor_starts_compressed_and_raw_processes(monkeypatch) -> None:
    processes: list[_FakeProcess] = []
    commands: list[list[str]] = []

    def popen(command, **_kwargs):
        commands.append(command)
        process = _FakeProcess()
        processes.append(process)
        return process

    monkeypatch.setattr(ffmpeg, "find_ffmpeg", lambda: "/usr/bin/ffmpeg")
    monkeypatch.setattr(ffmpeg.subprocess, "Popen", popen)
    monkeypatch.setattr(ffmpeg.threading, "Thread", _FakeThread)
    monkeypatch.setattr(ffmpeg, "frame_sync_args", lambda _: [])
    monkeypatch.setattr(ffmpeg, "_frame_index_args", lambda _: ())

    compressed = ffmpeg.FFmpegVideoDecompressor("compressed", jpeg_quality=80)
    compressed._start_process("h265")
    raw = ffmpeg.FFmpegVideoDecompressor("raw")
    raw._start_process("h264")

    assert commands[0][commands[0].index("-f") + 1] == "avi"
    assert commands[0][commands[0].index("-c:v") + 1] == "mjpeg"
    assert commands[1][commands[1].index("-c:v") + 1] == "ppm"
    assert processes[0].stdin is not None


def test_ffmpeg_decompressor_reports_start_error(monkeypatch) -> None:
    monkeypatch.setattr(ffmpeg, "frame_sync_args", lambda _: [])
    monkeypatch.setattr(ffmpeg, "_frame_index_args", lambda _: ())
    monkeypatch.setattr(ffmpeg, "find_ffmpeg", lambda: "/usr/bin/ffmpeg")
    monkeypatch.setattr(
        ffmpeg.subprocess,
        "Popen",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("cannot start")),
    )

    with pytest.raises(VideoEncoderError, match="Failed to start ffmpeg decoder"):
        ffmpeg.FFmpegVideoDecompressor()._start_process("h264")

    monkeypatch.setattr(ffmpeg, "find_ffmpeg", lambda: None)
    with pytest.raises(VideoEncoderError, match="ffmpeg not found"):
        ffmpeg.FFmpegVideoDecompressor()._start_process("h264")


def test_ffmpeg_decompressor_returns_pending_frame_before_queue() -> None:
    decoder = ffmpeg.FFmpegVideoDecompressor()
    decoder._process = _FakeProcess()
    decoder._codec_family = "h264"
    frame = DecompressedFrame(data=b"pending", width=1, height=1, is_jpeg=True)
    decoder._pending_frames.append(frame)

    assert decoder.decompress(b"packet", "h264") == frame


def test_ffmpeg_decompressor_flush_returns_pending_and_resets() -> None:
    decoder = ffmpeg.FFmpegVideoDecompressor()
    pending = DecompressedFrame(data=b"pending", width=1, height=1, is_jpeg=True)
    decoder._pending_frames.append(pending)
    assert decoder.flush() == [pending]

    process = _FakeProcess()
    decoder._process = process
    frame = DecompressedFrame(data=b"frame", width=1, height=1, is_jpeg=True)
    decoder._output_queue.put(ffmpeg._DecodedFrame(frame, packet_index=None))
    decoder._output_queue.put(None)
    decoder._stdout_thread = _FakeThread(lambda: None, True)
    decoder._stderr_thread = _FakeThread(lambda: None, True)
    assert decoder.flush() == [frame]
    assert decoder._process is None


def test_ffmpeg_decompressor_destructor_kills_running_process() -> None:
    decoder = ffmpeg.FFmpegVideoDecompressor()
    process = _FakeProcess(returncode=None)
    decoder._process = process

    decoder.__del__()

    assert process.killed is True


@pytest.mark.parametrize("binary", ["ffmpeg", "ffprobe"])
def test_find_binary_uses_portable_fallback(monkeypatch, binary, tmp_path):
    monkeypatch.setattr(ffmpeg.shutil, "which", lambda _name: None)
    paths = (tmp_path / "ffmpeg", tmp_path / "ffprobe")
    monkeypatch.setattr(portable_ffmpeg, "get_ffmpeg", lambda: paths)
    if binary == "ffmpeg":
        assert ffmpeg.find_ffmpeg() == str(paths[0])
    else:
        assert ffmpeg.find_ffprobe() == str(paths[1])


def test_probe_image_dimensions_can_disable_ffprobe(monkeypatch):
    def fail(_data):
        pytest.fail("GStreamer must not invoke ffprobe")

    monkeypatch.setattr(ffmpeg, "_ffprobe_image_dimensions", fail)
    assert ffmpeg.probe_image_dimensions(PROBE_JPEG, use_ffprobe=False) == (32, 32)
    with pytest.raises(VideoEncoderError, match="image dimensions"):
        ffmpeg.probe_image_dimensions(b"invalid", use_ffprobe=False)


def test_find_binary_prefers_system_install(monkeypatch):
    def fail():
        pytest.fail("System binaries must take precedence")

    monkeypatch.setattr(portable_ffmpeg, "get_ffmpeg", fail)
    monkeypatch.setattr(ffmpeg.shutil, "which", lambda name: f"/usr/bin/{name}")
    assert ffmpeg.find_ffmpeg() == "/usr/bin/ffmpeg"
    assert ffmpeg.find_ffprobe() == "/usr/bin/ffprobe"


def test_find_binary_wraps_portable_download_failure(monkeypatch):
    def fail():
        raise OSError("download failed")

    monkeypatch.setattr(portable_ffmpeg, "get_ffmpeg", fail)
    monkeypatch.setattr(ffmpeg.shutil, "which", lambda _name: None)
    with pytest.raises(
        VideoEncoderError, match="Could not obtain portable FFmpeg: download failed"
    ):
        ffmpeg.find_ffmpeg()


def test_find_binary_without_system_or_portable_dependency(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ffmpeg.shutil, "which", lambda _name: None)
    monkeypatch.setitem(sys.modules, "portable_ffmpeg", None)

    assert ffmpeg.find_ffmpeg() is None
    assert ffmpeg.find_ffprobe() is None


def test_ffmpeg_decompressor_passes_existing_ivf_stream_through() -> None:
    header = b"DKIF" + bytes(28)
    dec = ffmpeg.FFmpegVideoDecompressor()
    assert dec._format_packet(header + b"first", "vp9") == header + b"first"
    # Later pieces continue the caller's own IVF framing and must not be wrapped again.
    assert dec._format_packet(b"continuation", "vp9") == b"continuation"


def _pipe(data: bytes) -> IO[bytes]:
    file = tempfile.TemporaryFile()  # noqa: SIM115
    file.write(data)
    file.seek(0)
    return file


def test_read_jpeg_frames_splits_concatenated_images() -> None:
    with _pipe(PROBE_JPEG + PROBE_JPEG + b"\xff\xd8partial") as stream:
        frames = list(ffmpeg._read_jpeg_frames(stream))

    assert frames == [DecompressedFrame(PROBE_JPEG, width=32, height=32, is_jpeg=True)] * 2


def test_read_ppm_frames_uses_the_dimensions_of_each_image() -> None:
    with _pipe(b"P6\n2 1\n255\nabcdefP6\n1 1\n255\n\nxyP6\n2 2\n255\ncut") as stream:
        frames = list(ffmpeg._read_ppm_frames(stream))

    assert frames == [
        DecompressedFrame(b"abcdef", width=2, height=1, is_jpeg=False),
        DecompressedFrame(b"\nxy", width=1, height=1, is_jpeg=False),
    ]


def test_ffmpeg_decompressor_readers_without_pipes() -> None:
    decoder = ffmpeg.FFmpegVideoDecompressor()
    decoder._process = SimpleNamespace(stdout=None, stderr=None, stdin=None, poll=lambda: 0)

    decoder._read_stdout()
    decoder._read_stderr()
    decoder._codec_family = "h264"
    with pytest.raises(VideoEncoderError, match="process not started"):
        decoder.decompress(b"packet", "h264")

    decoder._process.stderr = _FakePipe([b"error\n"])
    decoder._read_stderr()
    assert decoder._stderr_lines == ["error"]


def test_frame_wait_stops_waiting_for_a_codec_that_buffers() -> None:
    timeouts: list[float | None] = []

    class EmptyQueue(Queue):
        def get(self, block: bool = True, timeout: float | None = None):
            timeouts.append(timeout if block else None)
            raise Empty

    wait = ffmpeg._FrameWait()
    for _ in range(5):
        assert wait.get(EmptyQueue()) is None
    assert timeouts == [1.0, 0.1, 0.1, None, None]

    queue: Queue[bytes] = Queue()
    queue.put(b"frame")
    assert wait.get(queue) == b"frame"
    wait.get(EmptyQueue())
    assert timeouts[-1] == 0.5


@pytest.mark.parametrize(
    ("codec_family", "packet", "sps", "has_slice"),
    [
        (
            "h264",
            b"\0\0\0\1\x67\x42\x0a\0\0\0\1\x68\xce\0\0\1\x65\x88",
            b"\x67\x42\x0a",
            True,
        ),
        ("h264", b"\0\0\1\x09\xf0\0\0\1\x67\x42", b"\x67\x42", False),
        ("h264", b"\0\0\1\x41\x9a\0\0\1\x67\x42", None, True),
        ("h264", b"\0\0\1\x68\xce", None, False),
        ("h264", b"\0\0\1", None, False),
        ("h265", b"\0\0\1\x40\1\x0c\0\0\1\x42\1\1\0\0\1\x26\1", b"\x42\1\1", True),
        ("h265", b"\0\0\1\x02\1\xd0", None, True),
    ],
)
def test_inspect_packet(
    codec_family: str, packet: bytes, sps: bytes | None, has_slice: bool
) -> None:
    content = ffmpeg._inspect_packet(packet, codec_family)

    assert (content.sps, content.has_slice) == (sps, has_slice)


def _encode_solid(
    encoder_name: str, colors: list[tuple[int, int, int]], *, width: int = 64, height: int = 64
) -> list[bytes]:
    encoder = ffmpeg.FFmpegVideoEncoder(
        width, height, encoder_name, input_pix_fmt="rgb24", is_low_latency=True
    )
    packets = [encoder.encode(bytes(color) * (width * height)) for color in colors]
    assert encoder.flush_packets() == []
    assert None not in packets
    return packets


def _center(frame: DecompressedFrame) -> tuple[int, ...]:
    if frame.is_jpeg:
        with Image.open(BytesIO(frame.data)) as image:
            assert image.size == (frame.width, frame.height)
            return image.getpixel((frame.width // 2, frame.height // 2))
    offset = (frame.height // 2 * frame.width + frame.width // 2) * 3
    return tuple(frame.data[offset : offset + 3])


_COLORS = [(200, 40, 40), (40, 200, 40), (40, 40, 200), (90, 90, 90)]


@needs_ffmpeg
@pytest.mark.parametrize("video_format", ["compressed", "raw"])
@pytest.mark.parametrize(
    ("encoder_name", "codec"), [("libx264", "h264"), ("libx265", "H265"), ("libvpx-vp9", "vp9")]
)
def test_low_latency_encode_and_decompress_return_every_frame_at_once(
    encoder_name: str, codec: str, video_format: str
) -> None:
    packets = _encode_solid(encoder_name, _COLORS)

    decoder = ffmpeg.FFmpegVideoDecompressor(video_format)
    frames = [decoder.decompress(packet, codec) for packet in packets]

    assert decoder.flush() == []
    for frame, color in zip(frames, _COLORS, strict=True):
        assert frame is not None
        assert _center(frame) == pytest.approx(color, abs=12)


@needs_ffmpeg
def test_ffmpeg_decompressor_restarts_when_the_resolution_changes() -> None:
    small = _encode_solid("libx264", _COLORS[:2], width=64, height=48)
    large = _encode_solid("libx264", _COLORS[2:], width=128, height=96)

    decoder = ffmpeg.FFmpegVideoDecompressor("raw")
    frames = [decoder.decompress(packet, "h264") for packet in small + large]
    frames.extend(decoder.flush())

    received = [frame for frame in frames if frame is not None]
    assert [(frame.width, frame.height) for frame in received] == [
        (64, 48),
        (64, 48),
        (128, 96),
        (128, 96),
    ]
    for frame, color in zip(received, _COLORS, strict=True):
        assert _center(frame) == pytest.approx(color, abs=12)


_BLUE, _GRAY = _COLORS[2], _COLORS[3]


def _decompress_all(packets: list[bytes], codec: str) -> list[tuple[DecompressedFrame, int]]:
    """Pair each frame with the packet that ``skipped_packets`` says it came from."""
    decoder = ffmpeg.FFmpegVideoDecompressor("raw")
    frames = [decoder.decompress(packet, codec) for packet in packets]
    frames.extend(decoder.flush())
    index = -1
    paired = []
    for frame in frames:
        if frame is not None:
            index += 1 + frame.skipped_packets
            paired.append((frame, index))
    return paired


@needs_ffmpeg
def test_ffmpeg_decompressor_close_stops_the_process() -> None:
    packets = _encode_solid("libx264", _COLORS)
    decoder = ffmpeg.FFmpegVideoDecompressor("raw")
    decoder.close()
    decoder.decompress(packets[0], "h264")
    process, threads = decoder._process, [decoder._stdout_thread, decoder._stderr_thread]
    assert process is not None

    decoder.close()

    assert process.poll() is not None
    assert not any(thread is None or thread.is_alive() for thread in threads)
    restarted = decoder.decompress(packets[0], "h264")
    assert restarted is not None
    assert restarted.skipped_packets == 0
    decoder.close()


@needs_ffmpeg
def test_ffmpeg_decompressor_reports_packets_before_the_first_keyframe() -> None:
    old = _encode_solid("libx264", _COLORS[:2] * 2)
    new = _encode_solid("libx264", [_BLUE, _GRAY])

    paired = _decompress_all(old[1:] + new, "h264")

    assert [index for _, index in paired] == [3, 4]
    assert _center(paired[0][0]) == pytest.approx(_BLUE, abs=12)
    assert _center(paired[1][0]) == pytest.approx(_GRAY, abs=12)


@needs_ffmpeg
@pytest.mark.parametrize(("encoder_name", "codec"), [("libx264", "h264"), ("libx265", "h265")])
def test_ffmpeg_decompressor_reports_a_damaged_first_keyframe(
    encoder_name: str, codec: str
) -> None:
    old = _encode_solid(encoder_name, _COLORS[:2] * 2)
    slice_start = old[0].rindex(b"\0\0\1")
    old[0] = old[0][: slice_start + 6]
    new = _encode_solid(encoder_name, [_BLUE, _GRAY])

    paired = _decompress_all(old + new, codec)

    # Which frames of the damaged group are shown depends on the decoder.
    indexes = [index for _, index in paired]
    assert indexes[-2:] == [4, 5]
    assert 0 not in indexes
    colors = [*_COLORS[:2] * 2, _BLUE, _GRAY]
    for frame, index in paired:
        assert _center(frame) == pytest.approx(colors[index], abs=12)


@needs_ffmpeg
def test_ffmpeg_decompressor_reports_a_damaged_packet() -> None:
    packets = _encode_solid("libx264", _COLORS)
    packets.insert(2, packets[2][:6])

    paired = _decompress_all(packets, "h264")

    assert [index for _, index in paired] == [0, 1, 3, 4]


@needs_ffmpeg
def test_ffmpeg_decompressor_reports_vp9_packets_before_the_first_keyframe() -> None:
    packets = _encode_solid("libvpx-vp9", _COLORS)[1:] + _encode_solid("libvpx-vp9", [_BLUE])

    ((frame, index),) = _decompress_all(packets, "vp9")

    assert index == 3
    assert _center(frame) == pytest.approx(_BLUE, abs=12)


@needs_ffmpeg
def test_ffmpeg_decompressor_accepts_parameter_sets_in_their_own_packet() -> None:
    packets = _encode_solid("libx264", _COLORS)
    idr = packets[0].rindex(b"\0\0\1\x65")
    packets[:1] = [packets[0][:idr], packets[0][idr:]]

    paired = _decompress_all(packets, "h264")

    assert [index for _, index in paired] == [1, 2, 3, 4]


@needs_ffmpeg
def test_ffmpeg_decompressor_keeps_every_frame_of_a_stream_with_b_frames() -> None:
    encoder = ffmpeg.FFmpegVideoEncoder(
        64, 64, "libx264", input_pix_fmt="rgb24", preset="medium", extra_args=("-bf", "2")
    )
    shades = [index * 8 for index in range(20)]
    packets = [encoder.encode(bytes([shade]) * (64 * 64 * 3)) for shade in shades]
    packets.extend(encoder.flush_packets())

    paired = _decompress_all([packet for packet in packets if packet], "h264")

    assert [index for _, index in paired] == list(range(20))
    assert [_center(frame)[0] for frame, _ in paired] == pytest.approx(shades, abs=6)


@needs_ffmpeg
def test_ffmpeg_decompressor_reports_a_damaged_first_keyframe_with_b_frames() -> None:
    encoder = ffmpeg.FFmpegVideoEncoder(
        64,
        64,
        "libx264",
        input_pix_fmt="rgb24",
        preset="medium",
        gop_size=8,
        extra_args=("-bf", "2"),
    )
    shades = [index * 8 for index in range(24)]
    packets = [encoder.encode(bytes([shade]) * (64 * 64 * 3)) for shade in shades]
    intact = [packet for packet in [*packets, *encoder.flush_packets()] if packet]
    intact[0] = intact[0][: intact[0].rindex(b"\0\0\1") + 6]

    by_index = {index: _center(frame)[0] for frame, index in _decompress_all(intact, "h264")}

    assert [by_index[index] for index in range(8, 24)] == pytest.approx(shades[8:], abs=6)


@pytest.mark.parametrize(
    ("packet_indexes", "expected"),
    [
        # ffmpeg returns the first image at once and the others one packet late.
        ([0, 2, 3, 4, 5], [0, 0, 0, 0, 0]),
        # The first group is damaged: ffmpeg already waits at the first image.
        ([5, 6, 7], [4, 0, 0]),
    ],
)
def test_ffmpeg_decompressor_keeps_timestamps_when_b_frames_are_not_announced(
    packet_indexes: list[int], expected: list[int]
) -> None:
    decoder = ffmpeg.FFmpegVideoDecompressor("raw")
    decoder._codec_family = "h264"
    decoder._reorder_frames = None
    decoder._first_image_packet = 0
    decoder._has_b_slices = True
    image = DecompressedFrame(data=b"", width=1, height=1, is_jpeg=False)

    skipped = [
        decoder._with_skipped_packets(ffmpeg._DecodedFrame(image, index)).skipped_packets
        for index in packet_indexes
    ]

    assert skipped == expected


def test_ffmpeg_decompressor_starts_with_an_unreadable_parameter_set() -> None:
    assert ffmpeg._sps_to_reorder_frames(b"\x67\x64", "h264") == 0


@needs_ffmpeg
def test_ffmpeg_decompressor_carries_missing_packets_over_a_restart() -> None:
    small = _encode_solid("libx264", _COLORS[:2])
    large = _encode_solid("libx264", _COLORS[2:], width=128, height=96)

    paired = _decompress_all([*small, small[1][:6], *large], "h264")

    assert [index for _, index in paired] == [0, 1, 3, 4]


def test_ffmpeg_decompressor_without_a_keyframe_returns_pending_frames_first() -> None:
    decoder = ffmpeg.FFmpegVideoDecompressor()
    frame = DecompressedFrame(data=b"pending", width=1, height=1, is_jpeg=True)
    decoder._pending_frames.append(frame)

    assert decoder.decompress(b"\0\0\1\x41\x9a", "h264") == frame
    assert decoder.decompress(b"\0\0\1\x41\x9a", "h264") is None
    assert decoder._process is None


@pytest.mark.parametrize(
    ("help_text", "is_supported"),
    [(b"   direct            <boolean>    reduce buffering", True), (b"   file   <string>", False)],
)
def test_frame_index_args_need_unbuffered_printing(
    monkeypatch, help_text: bytes, is_supported: bool
) -> None:
    monkeypatch.setattr(
        ffmpeg.subprocess,
        "run",
        lambda args, **_kwargs: subprocess.CompletedProcess(args, 0, help_text, b""),
    )
    ffmpeg._frame_index_args.cache_clear()
    try:
        assert bool(ffmpeg._frame_index_args("ffmpeg")) is is_supported
    finally:
        ffmpeg._frame_index_args.cache_clear()


def test_frame_index_args_are_empty_when_ffmpeg_does_not_answer(monkeypatch) -> None:
    def timeout(*_args, **_kwargs):
        raise subprocess.TimeoutExpired("ffmpeg", 5)

    monkeypatch.setattr(ffmpeg.subprocess, "run", timeout)
    ffmpeg._frame_index_args.cache_clear()
    try:
        assert ffmpeg._frame_index_args("ffmpeg") == ()
    finally:
        ffmpeg._frame_index_args.cache_clear()


@needs_ffmpeg
def test_ffmpeg_decompressor_works_without_frame_indexes(monkeypatch) -> None:
    monkeypatch.setattr(ffmpeg, "_frame_index_args", lambda _: ())

    paired = _decompress_all(_encode_solid("libx264", _COLORS), "h264")

    assert [index for _, index in paired] == [0, 1, 2, 3]


def test_next_frame_index_gives_up_when_none_was_printed(monkeypatch) -> None:
    def get(*_args, **_kwargs):
        raise Empty

    decoder = ffmpeg.FFmpegVideoDecompressor()
    decoder._has_frame_index = True
    monkeypatch.setattr(decoder._frame_index_queue, "get", get)

    assert decoder._next_frame_index() is None


@needs_ffmpeg
@pytest.mark.parametrize("subsampling", [0, 2])
def test_ffmpeg_encoder_accepts_piped_jpegs(subsampling: int) -> None:
    encoder = ffmpeg.FFmpegVideoEncoder(64, 48, "libx264", input_pix_fmt=ffmpeg.JPEG_INPUT)
    packets = []
    for color in _COLORS:
        jpeg = BytesIO()
        Image.new("RGB", (64, 48), color).save(jpeg, format="JPEG", subsampling=subsampling)
        packets.append(encoder.encode(jpeg.getvalue()))
    packets = [packet for packet in [*packets, *encoder.flush_packets()] if packet is not None]

    decoder = ffmpeg.FFmpegVideoDecompressor("raw")
    frames = [decoder.decompress(packet, "h264") for packet in packets]

    for frame, color in zip(frames, _COLORS, strict=True):
        assert frame is not None
        # Full-range JPEG colors must be converted, not relabeled as limited range.
        assert _center(frame) == pytest.approx(color, abs=6)


@needs_ffmpeg
def test_ffmpeg_encoder_does_not_rotate_jpegs_by_their_exif_tag() -> None:
    exif = Image.Exif()
    exif[0x0112] = 6
    jpeg = BytesIO()
    Image.new("RGB", (64, 48), _BLUE).save(jpeg, format="JPEG", exif=exif)
    encoder = ffmpeg.FFmpegVideoEncoder(
        64, 48, "libx264", input_pix_fmt=ffmpeg.JPEG_INPUT, is_low_latency=True
    )

    packet = encoder.encode(jpeg.getvalue())

    assert encoder.flush_packets() == []
    assert packet is not None
    frame = ffmpeg.FFmpegVideoDecompressor("raw").decompress(packet, "h264")
    assert frame is not None
    assert (frame.width, frame.height) == (64, 48)


def test_ffmpeg_encoder_low_latency_reports_a_dead_process() -> None:
    encoder = ffmpeg.FFmpegVideoEncoder.__new__(ffmpeg.FFmpegVideoEncoder)
    encoder._process = _FakeProcess(returncode=1)
    encoder._stderr_lines = ["last error"]
    encoder._output_queue = Queue()
    encoder._output_queue.put(None)
    encoder._is_jpeg_input = False
    encoder._frame_wait = ffmpeg._FrameWait()

    with pytest.raises(VideoEncoderError, match="exited prematurely:\nlast error"):
        encoder.encode(b"frame")

    encoder._process = _FakeProcess(returncode=None)
    encoder._output_queue.put(None)
    assert encoder.encode(b"frame") is None


@needs_ffmpeg
def test_decode_video_keyframe_does_not_wait_for_reordered_frames(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ffmpeg_path = ffmpeg.find_ffmpeg()
    assert ffmpeg_path is not None
    keyframe = subprocess.run(
        [
            *(ffmpeg_path, "-v", "error", "-f", "lavfi", "-i", "testsrc=s=160x96"),
            *("-frames:v", "1", "-c:v", "libx264", "-bf", "3", "-f", "h264", "-"),
        ],
        check=True,
        capture_output=True,
    ).stdout

    def fail_wait(*_args: object) -> None:
        raise AssertionError("no other packet follows, so there is nothing to wait for")

    monkeypatch.setattr(ffmpeg._FrameWait, "get", fail_wait)

    frame = decode_video_keyframe(keyframe, "h264")

    assert frame is not None
    assert (frame.width, frame.height) == (160, 96)
    assert frame.data.startswith(b"\xff\xd8")
    assert decode_video_keyframe(b"\x00\x00\x00\x01\x65\x88", "h264") is None
