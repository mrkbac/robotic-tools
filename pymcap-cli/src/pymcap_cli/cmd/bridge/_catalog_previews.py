"""GPS tracks and preview frames of a recording for the Digitalis catalog.

Sampling mirrors Digitalis's local-folder catalog so served and local clips look the same.
"""

from __future__ import annotations

import shutil
import tempfile
import threading
import time
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING

from small_mcap import McapFile

from pymcap_cli.cmd.bridge._sensor_sampling import SensorSampler, sample_count
from pymcap_cli.core.sensor_decoder import GeoFix, SensorKind, is_decodable, sensor_kind
from pymcap_cli.exporters.frame_image import decode_camera_image, has_video_support
from pymcap_cli.exporters.image_exporter import has_pillow, image_to_jpeg_thumbnail

if TYPE_CHECKING:
    from pymcap_cli.index.derived import JsonValue

MAX_IMAGE_TOPICS = 2
PREVIEW_WIDTH = 240
_SANE_START_NS = 946_684_800 * 1_000_000_000  # 2000-01-01
_DAY_NS = 86_400 * 1_000_000_000
_FORMAT = 1  # raise it to make the previews of every recording again
_STALE_TMP_S = 86_400


def ns_to_rfc3339(timestamp_ns: int) -> str:
    seconds, nanoseconds = divmod(timestamp_ns, 1_000_000_000)
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(seconds)) + f".{nanoseconds:09d}Z"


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
    sane = [stamp for stamp in stamps if _SANE_START_NS <= stamp <= now_ns + _DAY_NS]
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


def _sample(
    recording: McapFile,
    out_dir: Path,
    url_prefix: str,
    bounds: tuple[int, int],
    *,
    has_previews: bool,
) -> dict[str, JsonValue]:
    """GPS tracks and preview frames from evenly picked chunks, one message per topic each."""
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
        clip_dir = out_dir / str(cameras.index(sample.topic))
        clip_dir.mkdir(exist_ok=True)
        (clip_dir / f"{len(offsets[sample.topic])}.jpg").write_bytes(jpeg)
        offsets[sample.topic].append(round((sample.log_time_ns - bounds[0]) / 1e9, 3))

    fields: dict[str, JsonValue] = {}
    if tracks := [{"topic": topic, "points": track} for topic, track in points.items() if track]:
        fields["tracks"] = tracks
    clips = [
        (topic, clip, f"{url_prefix}/{index}")
        for index, (topic, clip) in enumerate(offsets.items())
        if clip
    ]
    if clips:
        # One URL for all frames of a clip: spelled out, they would be most of a large catalog.
        fields["previews"] = [
            {"topic": topic, "offsets": clip, "url": f"{url}/{{index}}.jpg"}
            for topic, clip, url in clips
        ]
        _, first_clip, url = clips[0]
        fields["thumbnail"] = f"{url}/{len(first_clip) // 4}.jpg"
    return fields


def previews_version() -> int:
    """Grows with the format and with the installed optional tools.

    So previews made without a tool are made again once it is installed, but not the other way.
    """
    tools = 0 if not has_pillow() else 2 if has_video_support() else 1
    return _FORMAT * 10 + tools


def is_readable_version(version: int) -> bool:
    return version // 10 == _FORMAT


def previews_dir(store: Path, fingerprint: str, version: int) -> Path:
    """Where the frames of a recording are, which is also their URL below the catalog."""
    return store / "previews" / fingerprint / str(version)


def remove_stale_previews(store: Path) -> None:
    """Remove what killed processes left; another server may be writing the younger ones."""
    for tmp_dir in (store / "previews").glob("*/*.tmp-*"):
        with suppress(FileNotFoundError):
            if time.time() - tmp_dir.stat().st_mtime > _STALE_TMP_S:
                shutil.rmtree(tmp_dir)


def make_previews(path: Path, fingerprint: str, version: int, store: Path) -> dict[str, JsonValue]:
    """Catalog fields from the messages of one MCAP; the frames are written below ``store``."""
    out_dir = previews_dir(store, fingerprint, version)
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix=f"{version}.tmp-", dir=out_dir.parent))
    try:
        fields: dict[str, JsonValue] = {}
        with McapFile.open(path) as recording:
            bounds = None if recording.summary is None else time_bounds(recording, time.time_ns())
            if bounds is not None:
                # The offsets of previews count from this start.
                fields["start"] = ns_to_rfc3339(bounds[0])
                fields["end"] = ns_to_rfc3339(bounds[1])
                url_prefix = out_dir.relative_to(store).as_posix()
                has_previews = version % 10 > 0
                fields.update(
                    _sample(recording, tmp_dir, url_prefix, bounds, has_previews=has_previews)
                )
        for old in out_dir.parent.iterdir():
            if ".tmp-" not in old.name:
                shutil.rmtree(old, ignore_errors=True)
        try:
            tmp_dir.replace(out_dir)
        except OSError:
            if not out_dir.is_dir():  # else another server made it at the same moment
                raise
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    return fields
