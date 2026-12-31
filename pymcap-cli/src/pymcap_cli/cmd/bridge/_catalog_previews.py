"""GPS tracks and preview frames of a recording for the Digitalis catalog.

Sampling mirrors Digitalis's local-folder catalog so served and local clips look the same.
"""

from __future__ import annotations

import calendar
import heapq
import math
import os
import tempfile
import threading
import time
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING
from zipfile import BadZipFile, ZipFile

from small_mcap import McapFile

from pymcap_cli.cmd.bridge._sensor_sampling import SensorSampler, sample_count
from pymcap_cli.core.sensor_decoder import GeoFix, SensorKind, is_decodable, sensor_kind
from pymcap_cli.exporters.frame_image import decode_camera_image, has_video_support
from pymcap_cli.exporters.image_exporter import has_pillow, image_to_jpeg_thumbnail

if TYPE_CHECKING:
    from collections.abc import Callable

    from pymcap_cli.index.derived import JsonValue

MAX_IMAGE_TOPICS = 2
PREVIEW_WIDTH = 240
_SANE_START_NS = 946_684_800 * 1_000_000_000  # 2000-01-01
_DAY_NS = 86_400 * 1_000_000_000
LIST_POINTS = 20
_FORMAT = 1  # raise it to make the previews of every recording again
_STALE_TMP_S = 86_400


def ns_to_rfc3339(timestamp_ns: int) -> str:
    seconds, nanoseconds = divmod(timestamp_ns, 1_000_000_000)
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(seconds)) + f".{nanoseconds:09d}Z"


def rfc3339_to_ns(text: str) -> int:
    """Read what ``ns_to_rfc3339`` wrote."""
    seconds = calendar.timegm(time.strptime(text[:19], "%Y-%m-%dT%H:%M:%S"))
    return seconds * 1_000_000_000 + int(text[20:29])


def is_plausible_time(timestamp_ns: int, now_ns: int) -> bool:
    """Whether a clock was set: not before 2000, and not in the future."""
    return _SANE_START_NS <= timestamp_ns <= now_ns + _DAY_NS


def time_bounds(recording: McapFile, now_ns: int) -> tuple[int, int] | None:
    """Message time bounds, ignoring outlier chunk stamps (before 2000 or in the future)."""
    summary = recording.summary
    assert summary is not None
    stamps = [
        stamp
        for chunk in summary.chunk_indexes
        for stamp in (chunk.message_start_time, chunk.message_end_time)
    ]
    statistics = summary.statistics
    if not stamps and statistics is not None and statistics.message_count:
        stamps = [statistics.message_start_time, statistics.message_end_time]
    sane = [stamp for stamp in stamps if is_plausible_time(stamp, now_ns)]
    bounds = sane or stamps
    return (min(bounds), max(bounds)) if bounds else None


def camera_topics(recording: McapFile) -> list[str]:
    """Topics with pictures that can be decoded, the busiest first.

    Raw images come last: they are often another copy of a compressed topic.
    """
    summary = recording.summary
    assert summary is not None
    counts = {} if summary.statistics is None else summary.statistics.channel_message_counts
    is_counted = bool(counts)
    kinds = {SensorKind.COMPRESSED_IMAGE, SensorKind.RAW_IMAGE}
    if has_video_support():
        kinds.add(SensorKind.VIDEO)
    ranks: dict[str, tuple[bool, int]] = {}
    for channel in summary.channels.values():
        schema = summary.schemas.get(channel.schema_id)
        kind = sensor_kind(schema)
        is_empty = is_counted and not counts.get(channel.id)
        if kind in kinds and not is_empty and is_decodable(channel.message_encoding, schema):
            _, messages = ranks.get(channel.topic, (False, 0))
            is_raw = kind is SensorKind.RAW_IMAGE
            ranks[channel.topic] = (is_raw, messages - counts.get(channel.id, 0))
    return sorted(ranks, key=lambda topic: (ranks[topic], topic))


def shorten_track(points: list[list[float]], count: int) -> list[list[float]]:
    """At most ``count`` of the points, which keep the shape best: the ends, and then again and
    again the one farthest from the line so far."""
    if len(points) <= count:
        return points
    lon_scale = math.cos(math.radians(points[0][1]))
    flat = [(lon * lon_scale, lat) for lon, lat in points]

    def farthest(first: int, last: int) -> tuple[float, int, int, int]:
        (ax, ay), (bx, by) = flat[first], flat[last]
        dx, dy = bx - ax, by - ay
        length = dx * dx + dy * dy
        best, best_index = -1.0, first
        for index in range(first + 1, last):
            x, y = flat[index]
            along = 0.0 if length == 0 else ((x - ax) * dx + (y - ay) * dy) / length
            along = min(1.0, max(0.0, along))
            distance = math.hypot(x - ax - along * dx, y - ay - along * dy)
            if distance > best:
                best, best_index = distance, index
        return -best, best_index, first, last

    last = len(points) - 1
    kept = [0, last]
    segments = [farthest(0, last)]
    while len(kept) < count:
        _, index, before, after = heapq.heappop(segments)
        kept.append(index)
        for start, end in ((before, index), (index, after)):
            if end - start > 1:
                heapq.heappush(segments, farthest(start, end))
    return [points[index] for index in sorted(kept)]


def _sample(
    recording: McapFile,
    frames: ZipFile,
    url_prefix: str,
    bounds: tuple[int, int],
    *,
    has_previews: bool,
) -> dict[str, JsonValue]:
    """GPS tracks and preview frames from evenly picked chunks, one message per topic each.

    ``list`` is for the list of all recordings and stays small, ``details`` for one recording.
    """
    summary = recording.summary
    assert summary is not None
    # The busiest skip low rate copies, such as throttled streams.
    cameras = camera_topics(recording)[:MAX_IMAGE_TOPICS] if has_previews else []
    gps = {
        channel.topic
        for channel in summary.channels.values()
        if sensor_kind(summary.schemas.get(channel.schema_id)) is SensorKind.FIX
    }
    sampler = SensorSampler(recording, {*gps, *cameras}, start_ns=bounds[0], end_ns=bounds[1])

    points: dict[str, list[list[float]]] = {topic: [] for topic in sorted(gps)}
    offsets: dict[str, list[JsonValue]] = {topic: [] for topic in cameras}
    count = sample_count(min(sampler.duration_ns, bounds[1] - bounds[0]))
    for sample in sampler.sample(count, threading.Event()):
        if isinstance(sample.message, GeoFix):
            track = points[sample.topic]
            point = [round(sample.message.longitude, 5), round(sample.message.latitude, 5)]
            if not track or track[-1] != point:
                track.append(point)
            continue
        if sample.topic not in offsets:
            continue  # a GPS topic that also carries images
        if not bounds[0] <= sample.log_time_ns <= bounds[1]:
            continue  # a wrong time, which has no place on the timeline
        try:
            image = decode_camera_image(sample.message)
            jpeg = image_to_jpeg_thumbnail(image, PREVIEW_WIDTH)
        except Exception:  # noqa: BLE001, S112 - a damaged frame must not cost the others
            continue
        clip = offsets[sample.topic]
        frames.writestr(f"{cameras.index(sample.topic)}/{len(clip)}.jpg", jpeg)
        clip.append(round((sample.log_time_ns - bounds[0]) / 1e9, 3))

    listed: dict[str, JsonValue] = {}
    details: dict[str, JsonValue] = {}
    if tracks := {topic: track for topic, track in points.items() if track}:
        listed["tracks"] = [
            {"topic": topic, "points": shorten_track(track, LIST_POINTS)}
            for topic, track in tracks.items()
        ]
        details["tracks"] = [{"topic": topic, "points": track} for topic, track in tracks.items()]
    clips = [
        (topic, clip, f"{url_prefix}/{index}")
        for index, (topic, clip) in enumerate(offsets.items())
        if clip
    ]
    if clips:
        details["previews"] = [
            {"topic": topic, "offsets": clip, "url": f"{url}/{{index}}.jpg"}
            for topic, clip, url in clips
        ]
        _, first_clip, url = clips[0]
        listed["thumbnail"] = f"{url}/{len(first_clip) // 4}.jpg"
    return {
        # The offsets of previews count from this start.
        "list": {"start": ns_to_rfc3339(bounds[0]), "end": ns_to_rfc3339(bounds[1]), **listed},
        "details": details,
    }


def previews_version() -> int:
    """Grows with the format and with the installed optional tools.

    So previews made without a tool are made again once it is installed, but not the other way.
    """
    tools = 0 if not has_pillow() else 2 if has_video_support() else 1
    return _FORMAT * 10 + tools


def is_readable_version(version: int) -> bool:
    return version // 10 == _FORMAT


def previews_file(store: Path, fingerprint: str, version: int) -> Path:
    """The frames of a recording as ``<clip>/<index>.jpg``: one file, not hundreds of tiny ones."""
    return store / "previews" / fingerprint / f"{version}.zip"


def read_preview(store: Path, fingerprint: str, version: int, name: str) -> bytes | None:
    path = previews_file(store, fingerprint, version)
    try:
        with ZipFile(path) as frames:
            return frames.read(name)
    except BadZipFile:  # such as after a power cut
        with suppress(OSError):
            path.unlink()  # the next scan makes it again
        return None
    except (FileNotFoundError, PermissionError, KeyError):
        return None


def remove_stale_previews(store: Path) -> None:
    """Remove what killed processes left; another server may be writing the younger ones."""
    for tmp_file in (store / "previews").glob("*/*.tmp-*"):
        with suppress(OSError):
            if time.time() - tmp_file.stat().st_mtime > _STALE_TMP_S:
                tmp_file.unlink()


def make_previews(
    path: Path, fingerprint: str, version: int, store: Path, *, verify: Callable[[], None]
) -> dict[str, JsonValue]:
    """Catalog fields from the messages of one MCAP; the frames are written below ``store``.

    ``verify`` runs before the frames are published and raises when they must not be.
    """
    out_file = previews_file(store, fingerprint, version)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=f"{version}.tmp-", dir=out_file.parent)
    tmp_file = Path(name)
    try:
        fields: dict[str, JsonValue] = {}
        with (
            os.fdopen(descriptor, "wb") as stream,
            ZipFile(stream, "w") as frames,
            McapFile.open(path) as recording,
        ):
            bounds = None if recording.summary is None else time_bounds(recording, time.time_ns())
            if bounds is not None:
                url_prefix = f"previews/{fingerprint}/{version}"
                has_previews = version % 10 > 0
                fields = _sample(recording, frames, url_prefix, bounds, has_previews=has_previews)
        verify()
        try:
            tmp_file.replace(out_file)
        except PermissionError:
            if not out_file.is_file():  # else it is being read, which Windows doesn't allow
                raise
        for other in out_file.parent.glob("*.zip"):
            # A newer one is from another server on the same store, which has more tools.
            if int(other.stem) < version:
                with suppress(OSError):
                    other.unlink()
    finally:
        tmp_file.unlink(missing_ok=True)
    return fields
