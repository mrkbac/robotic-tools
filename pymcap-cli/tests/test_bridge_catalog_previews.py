"""Tests for the GPS tracks and preview frames of the Digitalis catalog."""

from __future__ import annotations

import base64
import io
import json
import os
import subprocess
import time
from itertools import pairwise
from typing import TYPE_CHECKING

import pymcap_cli.cmd.bridge._catalog_previews as catalog_previews_module
import pytest
from mcap_ros2_support_fast.writer import ROS2EncoderFactory
from PIL import Image
from pymcap_cli.cmd.bridge._catalog_previews import (
    make_previews,
    previews_version,
    read_preview,
    remove_stale_previews,
    shorten_track,
)
from small_mcap import CompressionType, McapWriter, Schema

if TYPE_CHECKING:
    from pathlib import Path

    from pymcap_cli.index.derived import JsonValue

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


def _make(recording: Path, store: Path) -> dict[str, JsonValue]:
    return make_previews(recording, "0a", previews_version(), store, verify=lambda: None)


def _frame(store: Path, url: str) -> bytes | None:
    """The frame at ``previews/<fingerprint>/<version>/<clip>/<index>.jpg``."""
    _, fingerprint, version, name = url.split("/", 3)
    return read_preview(store, fingerprint, int(version), name)


def test_make_previews_samples_tracks_and_previews(tmp_path: Path) -> None:
    recording = tmp_path / "example.mcap"
    _write_recording(recording, duration_s=60)

    fields = _make(recording, tmp_path)

    assert fields["list"]["start"] == "2023-11-14T22:13:20.000000000Z"
    assert fields["list"]["end"] == "2023-11-14T22:14:19.500000000Z"

    [track] = fields["details"]["tracks"]
    assert track["topic"] == "/gps/fix"
    assert 20 < len(track["points"]) <= 30
    [listed_track] = fields["list"]["tracks"]
    assert listed_track["topic"] == "/gps/fix"
    assert len(listed_track["points"]) == 20
    valid = {(round(13.4 + s * 0.0001, 5), round(52.5 + s * 0.0001, 5)) for s in range(60)}
    unusable = {(round(13.4 + s * 0.0001, 5), round(52.5 + s * 0.0001, 5)) for s in range(4, 60, 5)}
    assert {tuple(point) for point in track["points"]} <= valid - unusable

    previews = fields["details"]["previews"]
    assert [preview["topic"] for preview in previews] == ["/camera/front", "/camera/rear"]
    offsets = previews[0]["offsets"]
    assert 20 <= len(offsets) <= 30
    assert offsets == sorted(offsets)
    assert 0 <= offsets[0] < 3
    assert offsets[-1] <= 59.5
    clip = fields["list"]["thumbnail"].rpartition("/")[0]
    assert previews[0]["url"] == f"{clip}/{{index}}.jpg"
    assert fields["list"]["thumbnail"] == f"{clip}/{len(offsets) // 4}.jpg"
    assert _frame(tmp_path, f"{clip}/{len(offsets) - 1}.jpg") is not None
    assert _frame(tmp_path, f"{clip}/{len(offsets)}.jpg") is None
    jpeg = _frame(tmp_path, f"{clip}/0.jpg")
    assert jpeg is not None
    assert Image.open(io.BytesIO(jpeg)).size == (240, 120)


def test_make_previews_samples_json_encoded_foxglove_topics(tmp_path: Path) -> None:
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

    fields = _make(recording, tmp_path)

    [track] = fields["details"]["tracks"]
    assert track["points"][0] == [11.5, 48.1]
    assert len(track["points"]) >= 8
    [preview] = fields["details"]["previews"]
    assert preview["topic"] == "/camera/front"
    url = preview["url"].replace("{index}", "0")
    jpeg = _frame(tmp_path, url)
    assert jpeg is not None
    assert Image.open(io.BytesIO(jpeg)).size == (240, 180)


def test_make_previews_without_pillow_keeps_tracks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(catalog_previews_module, "has_pillow", lambda: False)
    recording = tmp_path / "example.mcap"
    _write_recording(recording, duration_s=20)

    fields = _make(recording, tmp_path)

    assert [track["topic"] for track in fields["details"]["tracks"]] == ["/gps/fix"]
    assert "previews" not in fields["details"]
    assert "thumbnail" not in fields["list"]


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


def test_make_previews_leaves_out_damaged_frames_only(tmp_path: Path) -> None:
    recording = tmp_path / "example.mcap"
    frames = [_png(4, 2)] * 20
    frames[0] = b"damaged"
    frames[4] = _png(1, 2000)  # too tall for a JPEG once scaled
    messages = [(_START_NS + i * _SECOND_NS, frame) for i, frame in enumerate(frames)]
    _write_images(recording, {"/CAM_FRONT": messages}, [])

    [preview] = _make(recording, tmp_path)["details"]["previews"]

    # Ten samples over 19 s; those at 0 and 4 s are the damaged ones.
    assert preview["offsets"] == [2, 6, 8, 10, 12, 14, 16, 18]


def test_make_previews_links_the_second_camera_when_the_first_is_damaged(tmp_path: Path) -> None:
    recording = tmp_path / "example.mcap"
    times = [_START_NS + i * _SECOND_NS for i in range(20)]
    images = {
        "/CAM_BACK": [(time, b"damaged") for time in times],
        "/CAM_FRONT": [(time, _png(4, 2)) for time in times],
    }
    _write_images(recording, images, [])

    [preview] = _make(recording, tmp_path)["details"]["previews"]

    assert preview["topic"] == "/CAM_FRONT"
    for index in range(len(preview["offsets"])):
        url = preview["url"].replace("{index}", str(index))
        assert _frame(tmp_path, url) is not None


def test_make_previews_spreads_previews_despite_a_message_at_time_zero(tmp_path: Path) -> None:
    recording = tmp_path / "example.mcap"
    messages = [(_START_NS + i * _SECOND_NS, _png(4, 2)) for i in range(21)]
    _write_images(recording, {"/CAM_FRONT": [(0, _png(4, 2)), *messages]}, [])

    [preview] = _make(recording, tmp_path)["details"]["previews"]

    assert preview["offsets"] == [0, 2, 4, 6, 8, 10, 12, 14, 16, 18]


def test_make_previews_prefers_cameras_with_messages(tmp_path: Path) -> None:
    recording = tmp_path / "example.mcap"
    messages = [(_START_NS + i * _SECOND_NS, _png(4, 2)) for i in range(4)]
    _write_images(recording, {"/CAM_FRONT": messages}, ["/CAM_BACK", "/CAM_BACK_LEFT"])

    previews = _make(recording, tmp_path)["details"]["previews"]

    assert [preview["topic"] for preview in previews] == ["/CAM_FRONT"]


def test_make_previews_ignores_images_on_a_gps_topic(tmp_path: Path) -> None:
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

    fields = _make(recording, tmp_path)

    assert [preview["topic"] for preview in fields["details"]["previews"]] == [
        "/CAM_BACK",
        "/CAM_FRONT",
    ]
    assert fields["details"]["tracks"] == [{"topic": "/mixed", "points": [[1.0, 1.0]]}]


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


def test_make_previews_previews_video_keyframes_and_raw_images(tmp_path: Path) -> None:
    recording = tmp_path / "example.mcap"
    _write_video_recording(recording)

    fields = _make(recording, tmp_path)

    video, raw = fields["details"]["previews"]
    assert video["topic"] == "/CAM_FRONT/video"
    assert video["offsets"] == [0, 2, 3, 4, 5, 7, 8, 9]
    assert raw["topic"] == "/CAM_BACK/image_raw"
    assert len(raw["offsets"]) == 8
    for preview, expected in ((video, (254, 0, 0)), (raw, (0, 0, 254))):
        url = preview["url"].replace("{index}", "7")
        jpeg = _frame(tmp_path, url)
        assert jpeg is not None
        pixel = Image.open(io.BytesIO(jpeg)).convert("RGB").getpixel((1, 0))
        assert pixel == pytest.approx(expected, abs=6)


def test_previews_version_grows_with_the_installed_tools(monkeypatch: pytest.MonkeyPatch) -> None:
    versions = []
    for has_pillow, has_video in ((False, False), (False, True), (True, False), (True, True)):
        monkeypatch.setattr(catalog_previews_module, "has_pillow", lambda has=has_pillow: has)
        monkeypatch.setattr(catalog_previews_module, "has_video_support", lambda has=has_video: has)
        versions.append(previews_version())

    assert versions == [10, 10, 11, 12]


def test_make_previews_without_ffmpeg_leaves_video_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recording = tmp_path / "example.mcap"
    _write_video_recording(recording)
    monkeypatch.setattr(catalog_previews_module, "has_video_support", lambda: False)

    [preview] = _make(recording, tmp_path)["details"]["previews"]

    assert preview["topic"] == "/CAM_BACK/image_raw"


def test_make_previews_replaces_older_ones_but_not_those_in_the_making(tmp_path: Path) -> None:
    recording = tmp_path / "example.mcap"
    _write_images(recording, {"/CAM_FRONT": [(_START_NS, _png(4, 2))]}, [])
    recording_dir = tmp_path / "previews" / "0a"
    recording_dir.mkdir(parents=True)
    for name in ("3.zip", "12.tmp-new", "12.tmp-stale"):
        (recording_dir / name).touch()
    two_days_ago = time.time() - 2 * 86_400
    os.utime(recording_dir / "12.tmp-stale", (two_days_ago, two_days_ago))

    _make(recording, tmp_path)
    _make(recording, tmp_path)
    remove_stale_previews(tmp_path)

    assert {path.name for path in recording_dir.iterdir()} == {
        "12.tmp-new",
        f"{previews_version()}.zip",
    }


def test_make_previews_keeps_newer_ones_of_another_server(tmp_path: Path) -> None:
    recording = tmp_path / "example.mcap"
    _write_images(recording, {"/CAM_FRONT": [(_START_NS, _png(4, 2))]}, [])
    newer = tmp_path / "previews" / "0a" / f"{previews_version() + 1}.zip"
    newer.parent.mkdir(parents=True)
    newer.touch()

    _make(recording, tmp_path)

    assert newer.exists()


def test_make_previews_publishes_nothing_of_a_changed_recording(tmp_path: Path) -> None:
    recording = tmp_path / "example.mcap"
    _write_images(recording, {"/CAM_FRONT": [(_START_NS, _png(4, 2))]}, [])

    def verify() -> None:
        raise ValueError("changed")

    with pytest.raises(ValueError, match="changed"):
        make_previews(recording, "0a", previews_version(), tmp_path, verify=verify)

    assert list((tmp_path / "previews" / "0a").iterdir()) == []


def test_make_previews_leaves_nothing_behind_when_it_fails(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        _make(tmp_path / "missing.mcap", tmp_path)

    assert list((tmp_path / "previews" / "0a").iterdir()) == []


def test_read_preview_of_a_damaged_file(tmp_path: Path) -> None:
    (tmp_path / "previews" / "0a").mkdir(parents=True)
    damaged = tmp_path / "previews" / "0a" / "12.zip"
    damaged.write_bytes(b"")

    assert read_preview(tmp_path, "0a", 12, "0/0.jpg") is None
    assert not damaged.exists()  # so it is made again


def test_shorten_track_keeps_the_ends_and_the_corners() -> None:
    corners = [[13.0, 52.0], [13.01, 52.0], [13.01, 52.01], [13.0, 52.01], [13.0, 52.0]]
    loop = [
        [start[0] + (end[0] - start[0]) * i / 10, start[1] + (end[1] - start[1]) * i / 10]
        for start, end in pairwise(corners)
        for i in range(10)
    ]
    loop.append(corners[-1])

    assert shorten_track(loop, 5) == corners


@pytest.mark.parametrize("count", [2, 3, 20])
def test_shorten_track_of_a_standing_robot(count: int) -> None:
    points = [[13.0, 52.0]] * 30

    assert shorten_track(points, count) == [[13.0, 52.0]] * count


def test_shorten_track_leaves_a_short_one_as_it_is() -> None:
    assert shorten_track([[13.0, 52.0]], 20) == [[13.0, 52.0]]
