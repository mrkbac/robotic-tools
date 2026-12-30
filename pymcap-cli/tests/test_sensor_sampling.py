"""Tests for reading evenly spaced sensor samples out of a recording."""

from __future__ import annotations

import json
import math
import threading
from typing import TYPE_CHECKING

import pytest
from pymcap_cli.cmd.bridge import _sensor_sampling
from pymcap_cli.cmd.bridge._sensor_sampling import (
    SensorSampler,
    assign_times,
    is_usable_fix,
    sample_count,
)
from pymcap_cli.core.sensor_decoder import GeoFix, VideoPacket
from small_mcap import ChunkIndex, CompressionType, McapFile, McapWriter

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

_SECOND_NS = 1_000_000_000
_H264_KEYFRAME = "AAAAAWWI"  # 00 00 00 01 65 88
_H264_DELTA_FRAME = "AAAAAUGa"  # 00 00 00 01 41 9a


def _chunk(start: int, end: int) -> ChunkIndex:
    return ChunkIndex(
        message_start_time=start,
        message_end_time=end,
        chunk_start_offset=start,
        chunk_length=1,
        message_index_offsets={1: 0},
        message_index_length=0,
        compression="",
        compressed_size=0,
        uncompressed_size=0,
    )


def _write(path: Path, messages: Sequence[tuple[int, str, Mapping[str, str | float]]]) -> None:
    """Fixes on ``/gps/fix`` and video on ``/CAM_FRONT``; small chunks hold one or two messages."""
    with path.open("wb") as stream:
        writer = McapWriter(stream, chunk_size=64, compression=CompressionType.NONE)
        writer.start()
        writer.add_schema(1, "foxglove.LocationFix", "jsonschema", b"{}")
        writer.add_schema(2, "foxglove.CompressedVideo", "jsonschema", b"{}")
        writer.add_channel(1, "/gps/fix", "json", 1)
        writer.add_channel(2, "/CAM_FRONT", "json", 2)
        for log_time, topic, message in messages:
            channel_id = 1 if topic == "/gps/fix" else 2
            data = json.dumps(message).encode()
            writer.add_message(channel_id, log_time, data, publish_time=log_time)
        writer.finish()


def _sampler(
    recording: McapFile, topics: set[str], *, start_ns: int = 0, end_ns: int = 3600 * _SECOND_NS
) -> SensorSampler:
    return SensorSampler(recording, topics, start_ns=start_ns, end_ns=end_ns)


@pytest.mark.parametrize(
    ("duration_s", "expected"),
    [(0, 8), (15, 8), (17, 9), (20, 10), (61, 31), (240, 120), (3600, 120)],
)
def test_sample_count_one_per_two_seconds_within_bounds(duration_s: int, expected: int) -> None:
    assert sample_count(duration_s * _SECOND_NS) == expected


def test_assign_times_gives_a_time_in_a_gap_to_the_next_chunk() -> None:
    first, second, third = _chunk(0, 9), _chunk(20, 29), _chunk(30, 39)

    assert assign_times([third, first, second], [0, 5, 12, 25, 38, 50]) == [
        (first, [0, 5]),
        (second, [12, 25]),
        (third, [38]),
    ]


def test_assign_times_without_chunks_is_empty() -> None:
    assert assign_times([], [0, 5]) == []


@pytest.mark.parametrize(
    ("latitude", "longitude", "status", "expected"),
    [
        (52.5, 13.4, 0, True),
        (-33.9, 151.2, None, True),
        (52.5, 13.4, -1, False),
        (0.0, 0.0, 0, False),
        (math.nan, 13.4, 0, False),
        (52.5, math.inf, 0, False),
        (90.5, 13.4, 0, False),
        (52.5, -180.5, 0, False),
    ],
)
def test_is_usable_fix_rejects_missing_and_impossible_positions(
    latitude: float, longitude: float, status: int | None, expected: bool
) -> None:
    assert is_usable_fix(GeoFix(latitude, longitude, status)) is expected


def test_sensor_sampler_sample_spreads_samples_and_skips_unusable_fixes(tmp_path: Path) -> None:
    path = tmp_path / "example.mcap"
    _write(
        path,
        [
            (second * _SECOND_NS, "/gps/fix", {"latitude": float(second), "longitude": 0.0})
            for second in range(21)
        ],
    )

    with McapFile.open(path) as recording:
        sampler = _sampler(recording, {"/gps/fix"})
        samples = list(sampler.sample(4))

    assert sampler.duration_ns == 20 * _SECOND_NS
    # The fix at 0 s is 0, 0, so the one after it stands in.
    assert [sample.log_time_ns // _SECOND_NS for sample in samples] == [1, 5, 10, 15]
    assert samples[1].message == GeoFix(5.0, 0.0, None)


def test_sensor_sampler_sample_takes_the_next_video_keyframe(tmp_path: Path) -> None:
    path = tmp_path / "example.mcap"
    _write(
        path,
        [
            (
                second * _SECOND_NS,
                "/CAM_FRONT",
                {
                    "format": "h264",
                    "data": _H264_KEYFRAME if second in {0, 3, 7} else _H264_DELTA_FRAME,
                },
            )
            for second in range(13)
        ],
    )

    with McapFile.open(path) as recording:
        samples = list(_sampler(recording, {"/CAM_FRONT"}).sample(6))

    # Wanted at 0, 2, 4, 6, 8 and 10 s; 4 and 6 s share a keyframe, none follows 8 s.
    assert [sample.log_time_ns // _SECOND_NS for sample in samples] == [0, 3, 7]
    assert samples[0].message == VideoPacket(b"\x00\x00\x00\x01\x65\x88", "h264")


def test_sensor_sampler_sample_is_in_time_order_per_topic(tmp_path: Path) -> None:
    path = tmp_path / "example.mcap"
    fixes = [
        (second * _SECOND_NS, "/gps/fix", {"latitude": 1.0, "longitude": 1.0})
        for second in range(21)
    ]
    video = [
        (second * _SECOND_NS, "/CAM_FRONT", {"format": "h264", "data": _H264_KEYFRAME})
        for second in range(21)
    ]
    _write(path, fixes + video)  # the topics' chunks overlap in time

    with McapFile.open(path) as recording:
        samples = list(_sampler(recording, {"/gps/fix", "/CAM_FRONT"}).sample(10))

    for topic in ("/gps/fix", "/CAM_FRONT"):
        times = [sample.log_time_ns // _SECOND_NS for sample in samples if sample.topic == topic]
        assert times == [0, 2, 4, 6, 8, 10, 12, 14, 16, 18]


def test_sensor_sampler_without_matching_topics_is_empty(tmp_path: Path) -> None:
    path = tmp_path / "example.mcap"
    _write(path, [(0, "/gps/fix", {"latitude": 1.0, "longitude": 1.0})])

    with McapFile.open(path) as recording:
        sampler = _sampler(recording, {"/CAM_BACK"})
        assert sampler.duration_ns == 0
        assert list(sampler.sample(8)) == []


def test_sensor_sampler_ignores_messages_outside_the_time_range(tmp_path: Path) -> None:
    path = tmp_path / "example.mcap"
    seconds = [0, *range(1000, 1021), 9_000]  # the first and last have a wrong time
    _write(
        path,
        [
            (second * _SECOND_NS, "/gps/fix", {"latitude": 1.0, "longitude": 1.0})
            for second in seconds
        ],
    )

    with McapFile.open(path) as recording:
        sampler = _sampler(
            recording, {"/gps/fix"}, start_ns=1000 * _SECOND_NS, end_ns=1020 * _SECOND_NS
        )
        samples = list(sampler.sample(4))

    assert sampler.duration_ns == 20 * _SECOND_NS
    assert [sample.log_time_ns // _SECOND_NS for sample in samples] == [1000, 1005, 1010, 1015]


def test_sensor_sampler_sample_stops_while_nothing_is_usable(tmp_path: Path) -> None:
    path = tmp_path / "example.mcap"
    no_fix = {"latitude": 0.0, "longitude": 0.0}
    fix = {"latitude": 1.0, "longitude": 1.0}
    _write(
        path,
        [(second * _SECOND_NS, "/gps/fix", fix if second else no_fix) for second in range(20)],
    )
    stop = threading.Event()
    stop.set()

    with McapFile.open(path) as recording:
        sampler = _sampler(recording, {"/gps/fix"})
        assert list(sampler.sample(8, stop)) == []
        assert len(list(sampler.sample(8))) == 8


def test_sensor_sampler_sample_reads_unusable_messages_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "example.mcap"
    _write(
        path,
        [
            (second * _SECOND_NS, "/gps/fix", {"latitude": 0.0, "longitude": 0.0})
            for second in range(40)
        ],
    )
    checked: list[GeoFix] = []

    def record_fix(fix: GeoFix) -> bool:
        checked.append(fix)
        return False

    monkeypatch.setattr(_sensor_sampling, "is_usable_fix", record_fix)
    with McapFile.open(path) as recording:
        assert list(_sampler(recording, {"/gps/fix"}).sample(20)) == []

    assert len(checked) <= 40
