"""Tests for the cached per-recording catalog index."""

from __future__ import annotations

import base64
import io
import json
import subprocess
import threading
from typing import TYPE_CHECKING

import pymcap_cli.cmd.bridge._catalog_index as catalog_index_module
import pytest
from mcap_ros2_support_fast.writer import ROS2EncoderFactory
from PIL import Image
from pymcap_cli.cmd.bridge._catalog_index import CatalogIndex
from pymcap_cli.cmd.bridge._sensor_sampling import SensorSample, SensorSampler
from small_mcap import CompressionType, McapWriter, Schema

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from pymcap_cli.cmd.bridge._library import JsonValue

_TIME = """
================================================================================
MSG: std_msgs/Header
builtin_interfaces/Time stamp
string frame_id
================================================================================
MSG: builtin_interfaces/Time
int32 sec
uint32 nanosec
"""
_NAVSATFIX = (
    """std_msgs/Header header
sensor_msgs/NavSatStatus status
float64 latitude
float64 longitude
float64 altitude
float64[9] position_covariance
uint8 position_covariance_type
================================================================================
MSG: sensor_msgs/NavSatStatus
int8 status
uint16 service
"""
    + _TIME
)
_COMPRESSED_IMAGE = "std_msgs/Header header\nstring format\nuint8[] data\n" + _TIME
_START_NS = 1_700_000_000_000_000_000
_SECOND_NS = 1_000_000_000


def _jpeg(width: int, height: int) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), (200, 30, 30)).save(buf, format="JPEG")
    return buf.getvalue()


def _write_recording(path: Path, duration_s: int) -> None:
    """GPS at 1 Hz (every 5th fix unusable), cameras at 2 Hz, 2 Hz and 0.1 Hz."""
    path.parent.mkdir(parents=True, exist_ok=True)
    schemas = {
        1: Schema(
            id=1, name="sensor_msgs/msg/NavSatFix", encoding="ros2msg", data=_NAVSATFIX.encode()
        ),
        2: Schema(
            id=2,
            name="sensor_msgs/msg/CompressedImage",
            encoding="ros2msg",
            data=_COMPRESSED_IMAGE.encode(),
        ),
    }
    encoders = ROS2EncoderFactory()
    frame = _jpeg(480, 240)
    with path.open("wb") as stream:
        writer = McapWriter(stream, chunk_size=4096, compression=CompressionType.NONE)
        writer.start(profile="ros2")
        for schema in schemas.values():
            writer.add_schema(schema.id, schema.name, schema.encoding, schema.data)
        writer.add_channel(1, "/gps/fix", "cdr", 1)
        writer.add_channel(2, "/camera/front", "cdr", 2)
        writer.add_channel(3, "/camera/rear", "cdr", 2)
        writer.add_channel(4, "/camera/front/throttled", "cdr", 2)
        encode_fix = encoders.encoder_for(schemas[1])
        encode_image = encoders.encoder_for(schemas[2])
        assert encode_fix is not None
        assert encode_image is not None
        for tick in range(duration_s * 2):
            log_time = _START_NS + tick * _SECOND_NS // 2
            if tick % 2 == 0:
                second = tick // 2
                unusable = second % 5 == 4
                fix = {
                    "status": {"status": -1 if unusable else 0, "service": 1},
                    "latitude": 52.5 + second * 0.0001,
                    "longitude": 13.4 + second * 0.0001,
                    "position_covariance": [0.0] * 9,
                }
                writer.add_message(1, log_time, bytes(encode_fix(fix)), publish_time=log_time)
            image = bytes(encode_image({"format": "jpeg", "data": frame}))
            writer.add_message(2, log_time, image, publish_time=log_time)
            writer.add_message(3, log_time, image, publish_time=log_time)
            if tick % 20 == 0:
                writer.add_message(4, log_time, image, publish_time=log_time)
        writer.finish()


def test_catalog_index_samples_tracks_and_previews(tmp_path: Path) -> None:
    recording = tmp_path / "example.mcap"
    _write_recording(recording, duration_s=60)
    index = CatalogIndex(tmp_path / "cache")

    assert index.get(recording, "example.mcap") is None
    index.wait()
    fields = index.get(recording, "example.mcap")

    assert fields is not None
    assert fields["topics"] == [
        {"name": "/camera/front", "schema": "sensor_msgs/msg/CompressedImage", "messages": 120},
        {
            "name": "/camera/front/throttled",
            "schema": "sensor_msgs/msg/CompressedImage",
            "messages": 6,
        },
        {"name": "/camera/rear", "schema": "sensor_msgs/msg/CompressedImage", "messages": 120},
        {"name": "/gps/fix", "schema": "sensor_msgs/msg/NavSatFix", "messages": 60},
    ]
    assert fields["messages"] == 306
    assert fields["start"] == "2023-11-14T22:13:20.000000000Z"
    assert fields["end"] == "2023-11-14T22:14:19.500000000Z"

    [track] = fields["tracks"]
    assert track["topic"] == "/gps/fix"
    assert 20 <= len(track["points"]) <= 30
    valid = {(round(13.4 + s * 0.0001, 5), round(52.5 + s * 0.0001, 5)) for s in range(60)}
    unusable = {(round(13.4 + s * 0.0001, 5), round(52.5 + s * 0.0001, 5)) for s in range(4, 60, 5)}
    assert {tuple(point) for point in track["points"]} <= valid - unusable

    previews = fields["previews"]
    assert [preview["topic"] for preview in previews] == ["/camera/front", "/camera/rear"]
    offsets = previews[0]["offsets"]
    assert 20 <= len(offsets) <= 30
    assert offsets == sorted(offsets)
    assert 0 <= offsets[0] < 3
    assert offsets[-1] <= 59.5
    clip = fields["thumbnail"].rpartition("/")[0]
    assert previews[0]["url"] == f"{clip}/{{index}}.jpg"
    assert fields["thumbnail"] == f"{clip}/{len(offsets) // 4}.jpg"
    clip_dir = tmp_path / "cache" / clip.removeprefix("previews/")
    assert len(list(clip_dir.iterdir())) == len(offsets)
    jpeg = (clip_dir / "0.jpg").read_bytes()
    assert Image.open(io.BytesIO(jpeg)).size == (240, 120)


def test_catalog_index_cache_hit_does_not_reopen_the_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recording = tmp_path / "example.mcap"
    _write_recording(recording, duration_s=20)
    first = CatalogIndex(tmp_path / "cache")
    first.get(recording, "example.mcap")
    first.wait()
    expected = first.get(recording, "example.mcap")

    def fail_open(*_args, **_kwargs):
        raise AssertionError("a cache hit must not read the recording")

    monkeypatch.setattr(catalog_index_module.McapFile, "open", fail_open)

    assert CatalogIndex(tmp_path / "cache").get(recording, "example.mcap") == expected
    summary = tmp_path / "cache" / expected["thumbnail"].removeprefix("previews/")
    assert json.loads((summary.parents[1] / "summary.json").read_text()) == expected


def test_catalog_index_reindexes_a_changed_file(tmp_path: Path) -> None:
    recording = tmp_path / "example.mcap"
    _write_recording(recording, duration_s=20)
    index = CatalogIndex(tmp_path / "cache")
    index.get(recording, "example.mcap")
    index.wait()

    _write_recording(recording, duration_s=30)

    assert index.get(recording, "example.mcap") is None
    index.wait()
    fields = index.get(recording, "example.mcap")
    assert fields is not None
    assert fields["messages"] == 30 + 60 + 60 + 3


def test_catalog_index_samples_json_encoded_foxglove_topics(tmp_path: Path) -> None:
    recording = tmp_path / "example.mcap"
    frame = base64.b64encode(_jpeg(320, 240)).decode()
    with recording.open("wb") as stream:
        writer = McapWriter(stream, chunk_size=2048, compression=CompressionType.NONE)
        writer.start()
        writer.add_schema(1, "foxglove.LocationFix", "jsonschema", b"{}")
        writer.add_schema(2, "foxglove.CompressedImage", "jsonschema", b"{}")
        writer.add_channel(1, "/gps/fix", "json", 1)
        writer.add_channel(2, "/camera/front", "json", 2)
        for second in range(20):
            log_time = _START_NS + second * _SECOND_NS
            fix = {"latitude": 48.1 + second * 0.001, "longitude": 11.5, "altitude": 500.0}
            image = {"format": "jpeg", "data": frame}
            writer.add_message(1, log_time, json.dumps(fix).encode(), publish_time=log_time)
            writer.add_message(2, log_time, json.dumps(image).encode(), publish_time=log_time)
        writer.finish()
    index = CatalogIndex(tmp_path / "cache")
    index.get(recording, "example.mcap")
    index.wait()

    fields = index.get(recording, "example.mcap")

    assert fields is not None
    [track] = fields["tracks"]
    assert track["points"][0] == [11.5, 48.1]
    assert len(track["points"]) >= 8
    [preview] = fields["previews"]
    assert preview["topic"] == "/camera/front"
    url = preview["url"].replace("{index}", "0").removeprefix("previews/")
    jpeg = (tmp_path / "cache" / url).read_bytes()
    assert Image.open(io.BytesIO(jpeg)).size == (240, 180)


def test_catalog_index_without_pillow_keeps_topics_and_tracks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(catalog_index_module, "has_pillow", lambda: False)
    recording = tmp_path / "example.mcap"
    _write_recording(recording, duration_s=20)
    index = CatalogIndex(tmp_path / "cache")
    index.get(recording, "example.mcap")
    index.wait()

    fields = index.get(recording, "example.mcap")

    assert fields is not None
    assert fields["messages"] == 20 + 40 + 40 + 2
    assert [track["topic"] for track in fields["tracks"]] == ["/gps/fix"]
    assert "previews" not in fields
    assert "thumbnail" not in fields


def _png(width: int, height: int) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), (200, 30, 30)).save(buf, format="PNG")
    return buf.getvalue()


def _write_images(path: Path, images: dict[str, list[tuple[int, bytes]]], empty: list[str]) -> None:
    """JSON images per topic as (log time, data), and channels without any message."""
    with path.open("wb") as stream:
        writer = McapWriter(stream, chunk_size=64, compression=CompressionType.NONE)
        writer.start()
        writer.add_schema(1, "foxglove.CompressedImage", "jsonschema", b"{}")
        for channel_id, topic in enumerate([*images, *empty], start=1):
            writer.add_channel(channel_id, topic, "json", 1)
        for channel_id, messages in enumerate(images.values(), start=1):
            for log_time, data in messages:
                message = json.dumps({"format": "", "data": base64.b64encode(data).decode()})
                writer.add_message(channel_id, log_time, message.encode(), publish_time=log_time)
        writer.finish()


def _index(recording: Path, cache_dir: Path) -> dict[str, JsonValue]:
    index = CatalogIndex(cache_dir)
    index.get(recording, "example.mcap")
    index.wait()
    fields = index.get(recording, "example.mcap")
    assert fields is not None
    return fields


def test_catalog_index_leaves_out_damaged_frames_only(tmp_path: Path) -> None:
    recording = tmp_path / "example.mcap"
    frames = [_png(4, 2)] * 20
    frames[0] = b"damaged"
    frames[4] = _png(1, 2000)  # too tall for a JPEG once scaled
    messages = [(_START_NS + i * _SECOND_NS, frame) for i, frame in enumerate(frames)]
    _write_images(recording, {"/CAM_FRONT": messages}, [])

    [preview] = _index(recording, tmp_path / "cache")["previews"]

    # Ten samples over 19 s; those at 0 and 4 s are the damaged ones.
    assert preview["offsets"] == [2, 6, 8, 10, 12, 14, 16, 18]


def test_catalog_index_links_the_second_camera_when_the_first_is_damaged(tmp_path: Path) -> None:
    recording = tmp_path / "example.mcap"
    times = [_START_NS + i * _SECOND_NS for i in range(20)]
    images = {
        "/CAM_BACK": [(time, b"damaged") for time in times],
        "/CAM_FRONT": [(time, _png(4, 2)) for time in times],
    }
    _write_images(recording, images, [])

    [preview] = _index(recording, tmp_path / "cache")["previews"]

    assert preview["topic"] == "/CAM_FRONT"
    for index in range(len(preview["offsets"])):
        url = preview["url"].replace("{index}", str(index))
        assert (tmp_path / "cache" / url.removeprefix("previews/")).is_file()


def test_catalog_index_spreads_previews_despite_a_message_at_time_zero(tmp_path: Path) -> None:
    recording = tmp_path / "example.mcap"
    messages = [(_START_NS + i * _SECOND_NS, _png(4, 2)) for i in range(21)]
    _write_images(recording, {"/CAM_FRONT": [(0, _png(4, 2)), *messages]}, [])

    [preview] = _index(recording, tmp_path / "cache")["previews"]

    assert preview["offsets"] == [0, 2, 4, 6, 8, 10, 12, 14, 16, 18]


def test_catalog_index_prefers_cameras_with_messages(tmp_path: Path) -> None:
    recording = tmp_path / "example.mcap"
    messages = [(_START_NS + i * _SECOND_NS, _png(4, 2)) for i in range(4)]
    _write_images(recording, {"/CAM_FRONT": messages}, ["/CAM_BACK", "/CAM_BACK_LEFT"])

    previews = _index(recording, tmp_path / "cache")["previews"]

    assert [preview["topic"] for preview in previews] == ["/CAM_FRONT"]


def test_catalog_index_ignores_images_on_a_gps_topic(tmp_path: Path) -> None:
    recording = tmp_path / "example.mcap"
    image = json.dumps({"format": "", "data": base64.b64encode(_png(4, 2)).decode()}).encode()
    with recording.open("wb") as stream:
        writer = McapWriter(stream, chunk_size=64, compression=CompressionType.NONE)
        writer.start()
        writer.add_schema(1, "foxglove.CompressedImage", "jsonschema", b"{}")
        writer.add_schema(2, "foxglove.LocationFix", "jsonschema", b"{}")
        writer.add_channel(1, "/CAM_FRONT", "json", 1)
        writer.add_channel(2, "/CAM_BACK", "json", 1)
        writer.add_channel(3, "/mixed", "json", 1)
        writer.add_channel(4, "/mixed", "json", 2)
        for second in range(20):
            log_time = _START_NS + second * _SECOND_NS
            writer.add_message(1, log_time, image, publish_time=log_time)
            writer.add_message(2, log_time, image, publish_time=log_time)
            fix = b'{"latitude": 1, "longitude": 1}'
            is_fix = second < 2
            writer.add_message(
                4 if is_fix else 3, log_time, fix if is_fix else image, publish_time=log_time
            )
        writer.finish()

    fields = _index(recording, tmp_path / "cache")

    assert [preview["topic"] for preview in fields["previews"]] == ["/CAM_BACK", "/CAM_FRONT"]
    assert fields["tracks"] == [{"topic": "/mixed", "points": [[1.0, 1.0]]}]


def _write_video_recording(path: Path) -> None:
    """A 10 s H.264 stream at 10 Hz with a keyframe every second, next to a raw camera."""
    stream = subprocess.run(
        [
            *("ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=red:s=320x160:r=10:d=10"),
            *("-c:v", "libx264", "-g", "10", "-bf", "0", "-x264-params", "aud=1:repeat-headers=1"),
            *("-f", "h264", "-"),
        ],
        check=True,
        capture_output=True,
    ).stdout
    delimiter = b"\x00\x00\x00\x01\x09"
    packets = [delimiter + packet for packet in stream.split(delimiter)[1:]]
    assert len(packets) == 100
    with path.open("wb") as file:
        writer = McapWriter(file, chunk_size=2048, compression=CompressionType.NONE)
        writer.start()
        writer.add_schema(1, "foxglove.CompressedVideo", "jsonschema", b"{}")
        writer.add_schema(2, "foxglove.RawImage", "jsonschema", b"{}")
        writer.add_channel(1, "/CAM_FRONT/video", "json", 1)
        writer.add_channel(2, "/CAM_BACK/image_raw", "json", 2)
        for index, packet in enumerate(packets):
            log_time = _START_NS + index * _SECOND_NS // 10
            video = {"format": "h264", "data": base64.b64encode(packet).decode()}
            writer.add_message(1, log_time, json.dumps(video).encode(), publish_time=log_time)
            raw = {
                "width": 2,
                "height": 1,
                "encoding": "rgb8",
                "step": 6,
                "data": base64.b64encode(b"\x00\x00\xff" * 2).decode(),
            }
            writer.add_message(2, log_time, json.dumps(raw).encode(), publish_time=log_time)
        writer.finish()


def test_catalog_index_previews_video_keyframes_and_raw_images(tmp_path: Path) -> None:
    recording = tmp_path / "example.mcap"
    _write_video_recording(recording)
    index = CatalogIndex(tmp_path / "cache")
    index.get(recording, "example.mcap")
    index.wait()

    fields = index.get(recording, "example.mcap")

    assert fields is not None
    video, raw = fields["previews"]
    assert video["topic"] == "/CAM_FRONT/video"
    assert video["offsets"] == [0, 2, 3, 4, 5, 7, 8, 9]
    assert raw["topic"] == "/CAM_BACK/image_raw"
    assert len(raw["offsets"]) == 8
    for preview, expected in ((video, (254, 0, 0)), (raw, (0, 0, 254))):
        url = preview["url"].replace("{index}", "7").removeprefix("previews/")
        pixel = Image.open(tmp_path / "cache" / url).convert("RGB").getpixel((1, 0))
        assert pixel == pytest.approx(expected, abs=6)


def test_catalog_index_without_ffmpeg_leaves_video_out_until_it_is_there(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    recording = tmp_path / "example.mcap"
    _write_video_recording(recording)

    def previewed_topics() -> list[str]:
        index = CatalogIndex(tmp_path / "cache")
        index.get(recording, "example.mcap")
        index.wait()
        fields = index.get(recording, "example.mcap")
        assert fields is not None
        return [preview["topic"] for preview in fields["previews"]]

    with monkeypatch.context() as patch:
        patch.setattr(catalog_index_module, "has_video_support", lambda: False)
        assert previewed_topics() == ["/CAM_BACK/image_raw"]
        assert "previews of video need ffmpeg" in capsys.readouterr().out

    assert previewed_topics() == ["/CAM_FRONT/video", "/CAM_BACK/image_raw"]


def test_catalog_index_reports_an_unwritable_cache_dir(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    recording = tmp_path / "example.mcap"
    _write_recording(recording, duration_s=10)
    cache_dir = tmp_path / "cache"
    cache_dir.write_text("not a directory")
    index = CatalogIndex(cache_dir)

    assert index.get(recording, "example.mcap") is None
    index.wait()

    assert "Catalog index failed" in capsys.readouterr().out
    assert index.get(recording, "example.mcap") is None
    index.wait()
    assert capsys.readouterr().out == ""


def test_catalog_index_close_stops_a_running_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    started = threading.Event()
    release = threading.Event()
    original_sample = SensorSampler.sample

    def blocking_sample(
        sampler: SensorSampler, count: int, stop: threading.Event
    ) -> Iterator[SensorSample]:
        started.set()
        release.wait(5)
        return original_sample(sampler, count, stop)

    monkeypatch.setattr(SensorSampler, "sample", blocking_sample)
    recording = tmp_path / "example.mcap"
    _write_recording(recording, duration_s=20)
    index = CatalogIndex(tmp_path / "cache")
    index.get(recording, "example.mcap")
    assert started.wait(5)

    index.close()
    release.set()
    index.wait()

    assert list((tmp_path / "cache").iterdir()) == []
    assert capsys.readouterr().out == ""
