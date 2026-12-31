"""Tests for reading evenly spaced sensor samples out of a recording."""

from __future__ import annotations

import json
import math
import threading
from itertools import pairwise
from typing import TYPE_CHECKING

import pytest
from pymcap_cli.cmd.bridge import _sensor_sampling
from pymcap_cli.cmd.bridge._sensor_sampling import (
    SensorSampler,
    assign_times,
    is_usable_fix,
    sample_count,
    spread_times,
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


def _write(
    path: Path,
    messages: Sequence[tuple[int, str, Mapping[str, str | float]]],
    chunk_size: int = 64,
) -> None:
    """Fixes on ``/gps/fix`` and video on ``/CAM_FRONT``; one message per chunk by default."""
    with path.open("wb") as stream:
        writer = McapWriter(stream, chunk_size=chunk_size, compression=CompressionType.NONE)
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
        sampler = SensorSampler(recording, {"/gps/fix"})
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
        samples = list(SensorSampler(recording, {"/CAM_FRONT"}).sample(6))

    # Wanted at 0, 2, 4, 6, 8 and 10 s; 4 and 6 s share a keyframe, none follows 8 s.
    assert [sample.log_time_ns // _SECOND_NS for sample in samples] == [0, 3, 7]
    assert samples[0].message == VideoPacket(b"\x00\x00\x00\x01\x65\x88", "h264")


def test_sensor_sampler_sample_finds_keyframes_10_s_apart(tmp_path: Path) -> None:
    path = tmp_path / "example.mcap"
    _write(
        path,
        [
            (
                second * _SECOND_NS,
                "/CAM_FRONT",
                {
                    "format": "h264",
                    "data": _H264_KEYFRAME if second % 10 == 5 else _H264_DELTA_FRAME,
                },
            )
            for second in range(81)
        ],
    )

    with McapFile.open(path) as recording:
        samples = list(SensorSampler(recording, {"/CAM_FRONT"}).sample(4))

    assert [sample.log_time_ns // _SECOND_NS for sample in samples] == [5, 25, 45, 65]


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
        samples = list(SensorSampler(recording, {"/gps/fix", "/CAM_FRONT"}).sample(10))

    for topic in ("/gps/fix", "/CAM_FRONT"):
        times = [sample.log_time_ns // _SECOND_NS for sample in samples if sample.topic == topic]
        assert times == [0, 2, 4, 6, 8, 10, 12, 14, 16, 18]


def test_sensor_sampler_sample_passes_over_a_truncated_raw_image(tmp_path: Path) -> None:
    path = tmp_path / "example.mcap"
    raw = {"width": 2, "height": 2, "encoding": "rgb8", "step": 6}
    with path.open("wb") as stream:
        writer = McapWriter(stream, compression=CompressionType.NONE)
        writer.start()
        writer.add_schema(1, "foxglove.RawImage", "jsonschema", b"{}")
        writer.add_channel(1, "/CAM_FRONT", "json", 1)
        for log_time, data in ((0, "c2hvcnQ="), (1, "YWJjZGVmYWJjZGVm")):
            message = json.dumps({**raw, "data": data}).encode()
            writer.add_message(1, log_time, message, publish_time=log_time)
        writer.finish()

    with McapFile.open(path) as recording:
        samples = list(SensorSampler(recording, {"/CAM_FRONT"}).sample(1))

    assert [sample.log_time_ns for sample in samples] == [1]


def test_sensor_sampler_without_matching_topics_is_empty(tmp_path: Path) -> None:
    path = tmp_path / "example.mcap"
    _write(path, [(0, "/gps/fix", {"latitude": 1.0, "longitude": 1.0})])

    with McapFile.open(path) as recording:
        sampler = SensorSampler(recording, {"/CAM_BACK"})
        assert sampler.duration_ns == 0
        assert list(sampler.sample(8)) == []


@pytest.mark.parametrize("outlier", [0, 996_400, 1_003_600, 9_000_000])
@pytest.mark.parametrize("chunk_size", [64, 512])
def test_sensor_sampler_sample_keeps_its_spread_despite_a_wrong_time(
    tmp_path: Path, outlier: int, chunk_size: int
) -> None:
    path = tmp_path / "example.mcap"
    seconds = [*range(1_000_000, 1_000_300), outlier, *range(1_000_300, 1_000_600)]
    fix = {"latitude": 1.0, "longitude": 1.0}
    _write(path, [(second * _SECOND_NS, "/gps/fix", fix) for second in seconds], chunk_size)

    with McapFile.open(path) as recording:
        samples = list(SensorSampler(recording, {"/gps/fix"}).sample(120))

    times = [sample.log_time_ns // _SECOND_NS for sample in samples]
    times = [time for time in times if time != outlier]
    assert len(times) >= 100
    assert max(after - before for before, after in pairwise(times)) <= 12
    assert times[0] <= 1_000_012
    assert times[-1] >= 1_000_580


@pytest.mark.parametrize("chunk_size", [64, 1_000_000])
def test_sensor_sampler_sample_every_plans_no_more_than_there_is(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, chunk_size: int
) -> None:
    """Such as when one time is years late, in the only chunk of a recording."""
    planned: list[int] = []

    def spread(chunks: Sequence[ChunkIndex], count: int, **bounds: int) -> list[int]:
        planned.append(count)
        return spread_times(chunks, count, **bounds)

    monkeypatch.setattr(_sensor_sampling, "spread_times", spread)
    year = 365 * 86_400
    times_s = [0, 1, 2, 3, 4, year]
    recording = tmp_path / "recording.mcap"
    fixes = [
        (time_s * _SECOND_NS, "/gps/fix", {"latitude": 1.0, "longitude": 2.0}) for time_s in times_s
    ]
    _write(recording, fixes, chunk_size)

    with McapFile.open(recording) as opened:
        samples = list(SensorSampler(opened, ["/gps/fix"]).sample_every(2 * _SECOND_NS))

    assert [sample.log_time_ns // _SECOND_NS for sample in samples] == [0, 2, 4, year]
    assert all(count <= len(times_s) for count in planned)


def test_spread_times_is_even_over_chunks_of_any_length() -> None:
    chunks = [_chunk(0, 9), _chunk(10, 40)]

    assert spread_times(chunks, 4) == [0, 10, 20, 30]


def test_spread_times_gives_a_long_gap_few_times() -> None:
    starts = (0, 100, 200, 300, 1_000_000, 1_000_100)
    chunks = [_chunk(start * _SECOND_NS, (start + 100) * _SECOND_NS) for start in starts]

    times = [time // _SECOND_NS for time in spread_times(chunks, 9)]

    # The gap weighs as much as 4 of the 5 usual chunks.
    assert times[:3] == [0, 100, 200]
    assert len([time for time in times if 400 < time < 1_000_000]) == 3
    assert times[-2:] == [1_000_000, 1_000_100]


def test_spread_times_leaves_out_times_outside_the_bounds() -> None:
    chunks = [_chunk(0, 1020), _chunk(1010, 1020), _chunk(1020, 9_000_000)]

    assert spread_times(chunks, 4, start_ns=1000, end_ns=1040) == [1000, 1010, 1020, 1030]


def test_spread_times_with_a_last_chunk_of_one_message() -> None:
    chunks = [_chunk(0, 599 * _SECOND_NS), _chunk(600 * _SECOND_NS, 600 * _SECOND_NS)]

    assert spread_times(chunks, 4) == [0, 150 * _SECOND_NS, 300 * _SECOND_NS, 450 * _SECOND_NS]


def test_spread_times_with_topics_in_chunks_that_start_together() -> None:
    chunks = [
        _chunk(start * 100 * _SECOND_NS + topic, (start + 1) * 100 * _SECOND_NS)
        for start in range(6)
        for topic in range(20)
    ]

    times = [round(time / _SECOND_NS) for time in spread_times(chunks, 12)]

    assert times == [0, 50, 100, 150, 200, 250, 300, 350, 400, 450, 500, 550]


def test_spread_times_with_a_chunk_that_ends_before_it_starts() -> None:
    assert spread_times([_chunk(0, 5), _chunk(10, 3)], 2) == [0, 5]


def test_spread_times_of_a_single_instant() -> None:
    assert spread_times([_chunk(5, 5)], 8) == [5]


def test_assign_times_prefers_the_last_chunk_to_start() -> None:
    long, first, second = _chunk(0, 1000), _chunk(10, 19), _chunk(30, 39)

    assert assign_times([long, first, second], [12, 25, 32]) == [
        (first, [12]),
        (long, [25]),
        (second, [32]),
    ]


def test_sensor_sampler_sample_uses_every_chunk_of_the_same_range(tmp_path: Path) -> None:
    path = tmp_path / "example.mcap"
    fix = {"latitude": 1.0, "longitude": 1.0}
    seconds = [second for start in range(1, 4) for second in (0, start, start + 3, start + 6, 20)]
    _write(path, [(second * _SECOND_NS, "/gps/fix", fix) for second in seconds], 320)

    with McapFile.open(path) as recording:
        samples = list(SensorSampler(recording, {"/gps/fix"}).sample(10))

    assert [sample.log_time_ns // _SECOND_NS for sample in samples] == [0, 2, 4, 6, 8, 20]


def test_sensor_sampler_sample_skips_messages_that_break_the_decoder(tmp_path: Path) -> None:
    path = tmp_path / "example.mcap"
    with path.open("wb") as stream:
        writer = McapWriter(stream, chunk_size=64, compression=CompressionType.NONE)
        writer.start()
        writer.add_schema(1, "foxglove.LocationFix", "jsonschema", b"{}")
        writer.add_channel(1, "/gps/fix", "json", 1)
        writer.add_message(1, 0, b"[" * 200_000, publish_time=0)
        writer.add_message(1, 1, b'{"latitude": 1, "longitude": 1}', publish_time=1)
        writer.finish()

    with McapFile.open(path) as recording:
        samples = list(SensorSampler(recording, {"/gps/fix"}).sample(8))

    assert [sample.log_time_ns for sample in samples] == [1]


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
        sampler = SensorSampler(recording, {"/gps/fix"})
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
        assert list(SensorSampler(recording, {"/gps/fix"}).sample(20)) == []

    assert len(checked) <= 40
