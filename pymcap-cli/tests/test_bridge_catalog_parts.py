"""Tests for combining the files of a split recording in the Digitalis catalog."""

from __future__ import annotations

from itertools import pairwise

from pymcap_cli.cmd.bridge._catalog_parts import (
    merge_counts,
    merge_details,
    merge_listed,
    merge_topics,
)
from pymcap_cli.cmd.bridge._catalog_previews import rfc3339_to_ns
from pymcap_cli.index.derived import TopicSchema

_IMU = TopicSchema("/imu", "sensor_msgs/msg/Imu")
_LIDAR = TopicSchema("/LIDAR_TOP", "sensor_msgs/msg/PointCloud2")
_CAMERA = "/CAM_FRONT/image_rect_compressed"


def test_rfc3339_to_ns_keeps_nanoseconds() -> None:
    assert rfc3339_to_ns("2023-11-14T22:13:21.500000007Z") == 1_700_000_001_500_000_007


def test_merge_topics_has_each_topic_once_by_name() -> None:
    other = TopicSchema("/imu", "example/Imu")
    assert merge_topics([(_IMU,), (_LIDAR, _IMU)]) == (_LIDAR, _IMU)
    assert merge_topics([(_IMU,), (other,)]) == (TopicSchema("/imu", "(multiple)"),)


def test_merge_counts_adds_what_is_known() -> None:
    parts = [{_IMU: 100, _LIDAR: None}, {_IMU: 20}, {_IMU: None, _LIDAR: None}]
    assert merge_counts(parts) == {_LIDAR: None, _IMU: 120}


def test_merge_listed_spans_all_files() -> None:
    track = [[103.0, 1.0], [103.1, 1.0]]
    assert merge_listed(
        [
            {
                "messages": 2,
                "start": "2023-11-14T22:13:20.000000000Z",
                "end": "2023-11-14T22:13:21.000000000Z",
                "tracks": [{"topic": "/gps/fix", "points": track}],
            },
            {"messages": 0},
            {
                "messages": 3,
                "start": "2023-11-14T22:13:20.900000000Z",
                "end": "2023-11-14T22:14:00.000000000Z",
                "tracks": [{"topic": "/gps/fix", "points": [[103.2, 1.1]]}],
                "thumbnail": "previews/b/12/0/2.jpg",
            },
        ]
    ) == {
        "messages": 5,
        "start": "2023-11-14T22:13:20.000000000Z",
        "end": "2023-11-14T22:14:00.000000000Z",
        "tracks": [{"topic": "/gps/fix", "points": [*track, [103.2, 1.1]]}],
        "thumbnail": "previews/b/12/0/2.jpg",
    }


def test_merge_listed_keeps_tracks_short() -> None:
    parts = [
        {"tracks": [{"topic": "/gps/fix", "points": [[part + i / 20, i % 2] for i in range(20)]}]}
        for part in range(5)
    ]
    points = merge_listed(parts)["tracks"][0]["points"]
    assert len(points) == 20
    assert (points[0], points[-1]) == ([0, 0], [4.95, 1])


def test_merge_details_puts_previews_on_one_timeline() -> None:
    first = {
        "tracks": [{"topic": "/gps/fix", "points": [[103.0, 1.0]]}],
        "previews": [{"topic": _CAMERA, "offsets": [0, 2.5], "url": "previews/a/12/0/{index}.jpg"}],
    }
    second = {
        "tracks": [{"topic": "/gps/fix", "points": [[103.1, 1.0]]}],
        "previews": [{"topic": _CAMERA, "offsets": [0.5], "url": "previews/b/12/1/{index}.jpg"}],
    }
    times = {"start": "2023-11-14T22:13:20.250000000Z", "end": "2023-11-14T22:13:25.000000000Z"}
    later = {"start": "2023-11-14T22:13:26.000000000Z", "end": "2023-11-14T22:13:30.000000000Z"}

    assert merge_details([(times, first), ({"messages": 0}, {}), (later, second)]) == {
        "tracks": [{"topic": "/gps/fix", "points": [[103.0, 1.0], [103.1, 1.0]]}],
        "previews": [
            {
                "topic": _CAMERA,
                "frames": [
                    {"offset": 0, "url": "previews/a/12/0/0.jpg"},
                    {"offset": 2.5, "url": "previews/a/12/0/1.jpg"},
                    {"offset": 6.25, "url": "previews/b/12/1/0.jpg"},
                ],
            }
        ],
    }


def test_merge_details_has_as_many_frames_as_one_long_file() -> None:
    parts = [
        (
            {
                "start": f"2023-11-14T{hour:02}:00:00.000000000Z",
                "end": f"2023-11-14T{hour:02}:59:59.000000000Z",
            },
            {
                "previews": [
                    {
                        "topic": _CAMERA,
                        "offsets": [30 * index for index in range(120)],
                        "url": f"previews/{hour}/12/0/{{index}}.jpg",
                    }
                ]
            },
        )
        for hour in range(10)
    ]
    frames = merge_details(parts)["previews"][0]["frames"]
    assert len(frames) == 120
    assert frames[0] == {"offset": 0, "url": "previews/0/12/0/0.jpg"}
    assert frames[-1] == {"offset": 9 * 3600 + 119 * 30, "url": "previews/9/12/0/119.jpg"}
    gaps = [after["offset"] - before["offset"] for before, after in pairwise(frames)]
    assert (min(gaps), max(gaps)) == (300, 330)


def test_merge_details_prefers_the_cameras_of_most_files() -> None:
    cameras = [["/CAM_BACK", "/CAM_LEFT"], ["/CAM_FRONT", "/CAM_LEFT"], ["/CAM_FRONT"]]
    parts = [
        (
            {
                "start": f"2023-11-14T22:13:2{number}.000000000Z",
                "end": f"2023-11-14T22:13:2{number}.500000000Z",
            },
            {
                "previews": [
                    {"topic": topic, "offsets": [0], "url": f"{number}/{{index}}.jpg"}
                    for topic in topics
                ]
            },
        )
        for number, topics in enumerate(cameras)
    ]
    previews = merge_details(parts)["previews"]
    assert [preview["topic"] for preview in previews] == ["/CAM_LEFT", "/CAM_FRONT"]


def test_merge_ignores_the_time_of_a_file_from_before_the_clock_was_set() -> None:
    def preview(name: str) -> dict[str, list[dict[str, str | list[float]]]]:
        return {"previews": [{"topic": _CAMERA, "offsets": [1], "url": f"{name}/{{index}}.jpg"}]}

    boot = {
        "messages": 4,
        "start": "1970-01-01T00:00:05.000000000Z",
        "end": "1970-01-01T00:00:35.000000000Z",
    }
    drive = {
        "messages": 3,
        "start": "2023-11-14T22:13:20.000000000Z",
        "end": "2023-11-14T22:14:00.000000000Z",
    }

    assert merge_listed([boot, drive]) == {**drive, "messages": 7}
    (merged,) = merge_details([(boot, preview("boot")), (drive, preview("drive"))])["previews"]
    assert merged["frames"] == [{"offset": 1, "url": "drive/0.jpg"}]
    # Without a better one, that time is all there is.
    assert merge_listed([boot, boot]) == {**boot, "messages": 8}


def test_merge_details_limits_the_track_of_many_files() -> None:
    points = [[part + i / 100, i % 2] for part in range(50) for i in range(100)]
    parts = [
        ({}, {"tracks": [{"topic": "/gps/fix", "points": points[start : start + 100]}]})
        for start in range(0, 5000, 100)
    ]

    (track,) = merge_details(parts)["tracks"]

    assert len(track["points"]) == 2000
    assert (track["points"][0], track["points"][-1]) == ([0.0, 0], [49.99, 1])
