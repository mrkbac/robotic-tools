"""Per-recording catalog index (topics, time bounds, GPS tracks, preview frames), cached on disk.

Sampling mirrors Digitalis's local-folder catalog so served and local clips look the same.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor, wait
from typing import TYPE_CHECKING

from rich.markup import escape
from small_mcap import McapFile

from pymcap_cli.cmd.bridge._sensor_sampling import SensorSampler, sample_count
from pymcap_cli.cmd.bridge._shared import console
from pymcap_cli.core.sensor_decoder import GeoFix, SensorKind, is_decodable, sensor_kind
from pymcap_cli.exporters.frame_image import decode_camera_image, has_video_support
from pymcap_cli.exporters.image_exporter import has_pillow, image_to_jpeg_thumbnail

if TYPE_CHECKING:
    from pathlib import Path

    from pymcap_cli.cmd.bridge._library import JsonValue

MAX_IMAGE_TOPICS = 2
PREVIEW_WIDTH = 240
_SANE_START_NS = 946_684_800 * 1_000_000_000  # 2000-01-01
_DAY_NS = 86_400 * 1_000_000_000
_CACHE_FORMAT = "catalog-index-v4"


class IndexingStoppedError(Exception):
    """Raised inside an indexing job once its ``CatalogIndex`` is closed."""


def ns_to_rfc3339(timestamp_ns: int) -> str:
    seconds, nanoseconds = divmod(timestamp_ns, 1_000_000_000)
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(seconds)) + f".{nanoseconds:09d}Z"


def _time_bounds(recording: McapFile, now_ns: int) -> tuple[int, int] | None:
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


def _topics(recording: McapFile) -> list[JsonValue]:
    summary = recording.summary
    assert summary is not None
    counts = {} if summary.statistics is None else summary.statistics.channel_message_counts
    topics: dict[str, dict[str, JsonValue]] = {}
    for channel in summary.channels.values():
        schema = summary.schemas.get(channel.schema_id)
        schema_name = "" if schema is None else schema.name
        topic = topics.setdefault(channel.topic, {"name": channel.topic, "schema": schema_name})
        if topic["schema"] != schema_name:
            topic["schema"] = "(multiple)"
        if channel.id in counts:
            messages = topic.get("messages", 0)
            assert isinstance(messages, int)
            topic["messages"] = messages + counts[channel.id]
    return [topics[name] for name in sorted(topics)]


def _camera_topics(recording: McapFile) -> list[str]:
    """The busiest cameras, which skips low rate copies such as throttled streams.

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
    return sorted(ranks, key=lambda topic: (ranks[topic], topic))[:MAX_IMAGE_TOPICS]


def _sample(
    recording: McapFile,
    out_dir: Path,
    url_prefix: str,
    bounds: tuple[int, int],
    *,
    has_previews: bool,
    stop: threading.Event,
) -> dict[str, JsonValue]:
    """GPS tracks and preview frames from evenly picked chunks, one message per topic each.

    Raises IndexingStoppedError once ``stop`` is set.
    """
    summary = recording.summary
    assert summary is not None
    cameras = _camera_topics(recording) if has_previews else []
    gps = {
        channel.topic
        for channel in summary.channels.values()
        if sensor_kind(summary.schemas.get(channel.schema_id)) is SensorKind.FIX
    }
    sampler = SensorSampler(recording, {*gps, *cameras}, start_ns=bounds[0], end_ns=bounds[1])

    points: dict[str, list[list[float]]] = {topic: [] for topic in sorted(gps)}
    offsets: dict[str, list[JsonValue]] = {topic: [] for topic in cameras}
    count = sample_count(min(sampler.duration_ns, bounds[1] - bounds[0]))
    for sample in sampler.sample(count, stop):
        if stop.is_set():
            raise IndexingStoppedError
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
    if stop.is_set():
        raise IndexingStoppedError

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


def index_recording(
    path: Path,
    out_dir: Path,
    url_prefix: str,
    now_ns: int,
    *,
    has_previews: bool,
    stop: threading.Event,
) -> dict[str, JsonValue]:
    """Catalog fields for one MCAP; preview JPEGs are written below ``out_dir``.

    Raises IndexingStoppedError once ``stop`` is set.
    """
    with McapFile.open(path) as recording:
        summary = recording.summary
        if summary is None:
            return {}
        fields: dict[str, JsonValue] = {"topics": _topics(recording)}
        if summary.statistics is not None:
            fields["messages"] = summary.statistics.message_count
        bounds = _time_bounds(recording, now_ns)
        if bounds is not None:
            fields["start"] = ns_to_rfc3339(bounds[0])
            fields["end"] = ns_to_rfc3339(bounds[1])
            fields.update(
                _sample(
                    recording, out_dir, url_prefix, bounds, has_previews=has_previews, stop=stop
                )
            )
        return fields


class CatalogIndex:
    """Index recordings in the background and cache each one by path, size and mtime."""

    def __init__(self, cache_dir: Path, *, workers: int = 4) -> None:
        self.cache_dir = cache_dir
        self._executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="catalog")
        self._lock = threading.Lock()
        self._ready: dict[str, dict[str, JsonValue]] = {}
        self._pending: dict[str, Future[None]] = {}
        self._failed: set[str] = set()
        self._done = 0
        self._stop = threading.Event()
        # Previews depend on optional tools, so an index made without them is redone once
        # they are installed.
        self._has_previews = has_pillow()
        previews = "no-previews"
        if not self._has_previews:
            console.print("[yellow]Catalog previews need Pillow:[/] use pymcap-cli\\[bridge,image]")
        elif has_video_support():
            previews = "video-previews"
        else:
            previews = "previews"
            console.print(
                "[yellow]Catalog previews of video need ffmpeg:[/] use pymcap-cli\\[bridge,video]"
            )
        self._format = f"{_CACHE_FORMAT}-{previews}"

    def get(self, path: Path, label: str) -> dict[str, JsonValue] | None:
        """Cached fields for ``path``, or None while it is (re)indexed in the background."""
        stat = path.stat()
        key = hashlib.sha256(
            f"{self._format}\0{path.resolve()}\0{stat.st_size}\0{stat.st_mtime_ns}".encode()
        ).hexdigest()[:32]
        with self._lock:
            if key in self._ready:
                return self._ready[key]
            if key in self._pending or key in self._failed:
                return None
        summary_path = self.cache_dir / key / "summary.json"
        if summary_path.is_file():
            fields = json.loads(summary_path.read_text())
            with self._lock:
                self._ready[key] = fields
            return fields
        with self._lock:
            if key not in self._pending:
                self._pending[key] = self._executor.submit(self._index, path, key, label)
        return None

    def wait(self) -> None:
        """Block until every scheduled recording is indexed."""
        with self._lock:
            futures = list(self._pending.values())
        wait(futures)

    def close(self) -> None:
        """Cancel queued jobs and stop running ones; their partial output is discarded."""
        self._stop.set()
        self._executor.shutdown(wait=False, cancel_futures=True)

    def _index(self, path: Path, key: str, label: str) -> None:
        started = time.monotonic()
        tmp_dir = self.cache_dir / f"{key}.tmp-{threading.get_ident()}"
        try:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            tmp_dir.mkdir(parents=True)
            fields = index_recording(
                path,
                tmp_dir,
                f"previews/{key}",
                time.time_ns(),
                has_previews=self._has_previews,
                stop=self._stop,
            )
            (tmp_dir / "summary.json").write_text(json.dumps(fields))
            try:
                tmp_dir.replace(self.cache_dir / key)
            except OSError:
                shutil.rmtree(tmp_dir, ignore_errors=True)  # another server indexed it first
        except IndexingStoppedError:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            with self._lock:
                self._pending.pop(key, None)
            return
        except Exception as exc:  # noqa: BLE001 - one bad file must not stop the catalog
            shutil.rmtree(tmp_dir, ignore_errors=True)
            with self._lock:
                self._pending.pop(key, None)
                self._failed.add(key)
            console.print(
                f"[yellow]Catalog index failed[/] {escape(label)}: {escape(str(exc))}",
                soft_wrap=True,
            )
            return
        with self._lock:
            self._ready[key] = fields
            self._pending.pop(key, None)
            self._done += 1
            done, total = self._done, self._done + len(self._pending)
        console.print(
            f"[dim]Catalog indexed {done}/{total}[/] {escape(label)} "
            f"[dim]({time.monotonic() - started:.1f} s)[/]",
            soft_wrap=True,
        )
