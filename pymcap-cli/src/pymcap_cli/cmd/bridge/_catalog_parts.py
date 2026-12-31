"""Combine what the index knows about each file of a split ROS 2 recording."""

from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING, TypedDict

from pymcap_cli.cmd.bridge._catalog_previews import (
    LIST_POINTS,
    MAX_IMAGE_TOPICS,
    is_plausible_time,
    ns_to_rfc3339,
    rfc3339_to_ns,
    shorten_track,
)
from pymcap_cli.cmd.bridge._sensor_sampling import sample_count
from pymcap_cli.index.derived import TopicSchema, merge_schemas

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence


class Track(TypedDict):
    topic: str
    points: list[list[float]]


class Preview(TypedDict):
    topic: str
    offsets: list[float]
    url: str


class PreviewFrame(TypedDict):
    offset: float
    url: str


class MergedPreview(TypedDict):
    topic: str
    frames: list[PreviewFrame]


class ListedFields(TypedDict, total=False):
    """The fields of a recording in the list; ``start`` is what offsets of previews count from."""

    messages: int
    start: str
    end: str
    tracks: list[Track]
    thumbnail: str


class DetailFields(TypedDict, total=False):
    tracks: list[Track]
    previews: list[Preview]


class MergedDetails(TypedDict, total=False):
    tracks: list[Track]
    previews: list[MergedPreview]


@dataclass(frozen=True, slots=True)
class _TimeRange:
    start_ns: int
    end_ns: int


def _read_times(parts: Sequence[ListedFields]) -> list[_TimeRange | None]:
    """When each file was recorded, None for one that has no place on the timeline.

    That is an empty file, or one from before the clock was set if there are others.
    """
    times = [
        _TimeRange(rfc3339_to_ns(part["start"]), rfc3339_to_ns(part["end"]))
        if "start" in part and "end" in part
        else None
        for part in parts
    ]
    now_ns = time.time_ns()
    plausible = [
        times_of_file
        if times_of_file is not None
        and is_plausible_time(times_of_file.start_ns, now_ns)
        and is_plausible_time(times_of_file.end_ns, now_ns)
        else None
        for times_of_file in times
    ]
    return plausible if any(plausible) else times


def merge_topics(parts: Iterable[Iterable[TopicSchema]]) -> tuple[TopicSchema, ...]:
    schemas: dict[str, str] = {}
    for topics in parts:
        for topic in topics:
            known = schemas.get(topic.topic, topic.schema)
            schemas[topic.topic] = merge_schemas(known, topic.schema)
    return tuple(TopicSchema(topic, schemas[topic]) for topic in sorted(schemas))


def merge_counts(
    parts: Iterable[Mapping[TopicSchema, int | None]],
) -> dict[TopicSchema, int | None]:
    """A count is None when no file has one, as within a single file."""
    parts = list(parts)
    counts: dict[str, int] = {}
    for part in parts:
        for topic, count in part.items():
            if count is not None:
                counts[topic.topic] = counts.get(topic.topic, 0) + count
    return {topic: counts.get(topic.topic) for topic in merge_topics(parts)}


def _merge_tracks(parts: Iterable[Sequence[Track]]) -> list[Track]:
    points: dict[str, list[list[float]]] = {}
    for tracks in parts:
        for track in tracks:
            points.setdefault(track["topic"], []).extend(track["points"])
    return [{"topic": topic, "points": points[topic]} for topic in sorted(points)]


def merge_listed(parts: Sequence[ListedFields]) -> ListedFields:
    merged: ListedFields = {"messages": sum(part.get("messages", 0) for part in parts)}
    if times := [times for times in _read_times(parts) if times is not None]:
        merged["start"] = ns_to_rfc3339(min(part.start_ns for part in times))
        merged["end"] = ns_to_rfc3339(max(part.end_ns for part in times))
    if tracks := _merge_tracks(part.get("tracks", []) for part in parts):
        merged["tracks"] = [
            {"topic": track["topic"], "points": shorten_track(track["points"], LIST_POINTS)}
            for track in tracks
        ]
    if thumbnails := [part["thumbnail"] for part in parts if "thumbnail" in part]:
        merged["thumbnail"] = thumbnails[len(thumbnails) // 4]
    return merged


def merge_details(parts: Sequence[tuple[ListedFields, DetailFields]]) -> MergedDetails:
    """Tracks and previews on one timeline, with as many frames as one long file would have."""
    merged: MergedDetails = {}
    if tracks := _merge_tracks(details.get("tracks", []) for _, details in parts):
        merged["tracks"] = tracks
    timed = [
        (times, details)
        for times, (_, details) in zip(
            _read_times([listed for listed, _ in parts]), parts, strict=True
        )
        if times is not None
    ]
    if not timed:
        return merged
    start_ns = min(times.start_ns for times, _ in timed)
    count = sample_count(max(times.end_ns for times, _ in timed) - start_ns)
    clips: dict[str, list[PreviewFrame]] = {}
    files: Counter[str] = Counter()
    for times, details in timed:
        shift = (times.start_ns - start_ns) / 1e9
        for preview in details.get("previews", []):
            files[preview["topic"]] += 1
            clips.setdefault(preview["topic"], []).extend(
                {
                    "offset": round(shift + offset, 3),
                    "url": preview["url"].replace("{index}", str(index)),
                }
                for index, offset in enumerate(preview["offsets"])
            )
    if clips:
        # The cameras of most files, because the busiest ones can differ from file to file.
        merged["previews"] = [
            {"topic": topic, "frames": _thin_out(clips[topic], count)}
            for topic, _ in files.most_common(MAX_IMAGE_TOPICS)
        ]
    return merged


def _thin_out(frames: list[PreviewFrame], count: int) -> list[PreviewFrame]:
    frames = sorted(frames, key=lambda frame: frame["offset"])
    if len(frames) <= count:
        return frames
    return [frames[index * (len(frames) - 1) // (count - 1)] for index in range(count)]
