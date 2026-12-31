"""Read single camera frames and GPS fixes spread over a recording.

Only the chunks that hold a sample are decompressed, and a few more for video, so the number of
samples, not the recording's size, bounds the cost.
"""

from __future__ import annotations

import math
import sys
from bisect import bisect_right
from collections import deque
from dataclasses import dataclass
from itertools import pairwise
from typing import TYPE_CHECKING

from pymcap_cli.core.sensor_decoder import (
    GeoFix,
    RawImage,
    SensorMessage,
    VideoPacket,
    create_sensor_decoder,
)
from pymcap_cli.core.video_keyframe import is_video_keyframe

if TYPE_CHECKING:
    import threading
    from collections.abc import Callable, Collection, Iterator, Sequence

    from small_mcap import ChunkIndex, McapFile

SAMPLE_INTERVAL_NS = 2_000_000_000
MIN_SAMPLES = 8
MAX_SAMPLES = 120
# How far past its time a sample may be. Some encoders place a keyframe only every 10 s or more.
_SEARCH_NS = 30_000_000_000
# From this length on, a gap between chunk starts may count for less than it lasts.
_MIN_GAP_NS = 60_000_000_000
_MAX_GAP_FACTOR = 4
_STATUS_NO_FIX = -1


def sample_count(duration_ns: int) -> int:
    """One sample per ``SAMPLE_INTERVAL_NS`` of recording, within ``[MIN, MAX]_SAMPLES``."""
    return min(MAX_SAMPLES, max(MIN_SAMPLES, math.floor(duration_ns / SAMPLE_INTERVAL_NS + 0.5)))


@dataclass(frozen=True, slots=True)
class _Timeline:
    """The stretches between chunk starts, each with the length that it counts for."""

    edges: list[int]
    lengths: list[int]
    weights: list[int]


def _create_timeline(chunks: Sequence[ChunkIndex], start_ns: int, end_ns: int) -> _Timeline:
    edges = sorted({max(start_ns, min(end_ns, chunk.message_start_time)) for chunk in chunks})
    last_ns = min(end_ns, max(chunk.message_end_time for chunk in chunks))
    edges.append(max(edges[-1], last_ns))
    lengths = [end - start for start, end in pairwise(edges)]
    usual = sorted(lengths)[(len(lengths) - 1) * 9 // 10]
    longest = max(_MIN_GAP_NS, _MAX_GAP_FACTOR * usual)
    return _Timeline(edges, lengths, [min(length, longest) for length in lengths])


def spread_times(
    chunks: Sequence[ChunkIndex], count: int, *, start_ns: int = 0, end_ns: int = sys.maxsize
) -> list[int]:
    """``count`` ascending times over the chunks, even except for unusually long gaps.

    Times outside ``start_ns`` and ``end_ns`` are known to be wrong.

    A message with a wrong time leaves a gap of hours or decades to the others, and so does a
    long pause. Such a gap gets few times, so that they don't miss the rest of the recording.
    """
    timeline = _create_timeline(chunks, start_ns, end_ns)
    edges, lengths, weights = timeline.edges, timeline.lengths, timeline.weights
    total = sum(weights)
    if total == 0:
        return [edges[0]]

    times_ns: list[int] = []
    segment, passed = 0, 0  # passed: weight of the segments before this one
    for index in range(count):
        position = index * total // count
        while position >= passed + weights[segment]:
            passed += weights[segment]
            segment += 1
        within = (position - passed) * lengths[segment] // weights[segment]
        times_ns.append(edges[segment] + within)
    return times_ns


def assign_times(
    chunks: Sequence[ChunkIndex], times_ns: Sequence[int]
) -> list[tuple[ChunkIndex, list[int]]]:
    """Group the ascending ``times_ns`` by the chunk to look in first.

    That is the chunk that has the time, the last one to start if several do, or else the next.
    """
    ordered = sorted(chunks, key=lambda chunk: chunk.message_start_time)
    starts = [chunk.message_start_time for chunk in ordered]
    assigned: list[tuple[ChunkIndex, list[int]]] = []
    for time_ns in times_ns:
        following = bisect_right(starts, time_ns)
        chunk = next(
            (chunk for chunk in reversed(ordered[:following]) if chunk.message_end_time >= time_ns),
            None,
        )
        if chunk is None:
            if following == len(ordered):
                break
            chunk = ordered[following]
        if not assigned or assigned[-1][0] is not chunk:
            assigned.append((chunk, []))
        assigned[-1][1].append(time_ns)
    return assigned


def is_usable_fix(fix: GeoFix) -> bool:
    return (
        math.isfinite(fix.latitude)
        and math.isfinite(fix.longitude)
        and abs(fix.latitude) <= 90
        and abs(fix.longitude) <= 180
        and not (fix.latitude == 0 and fix.longitude == 0)
        and fix.status != _STATUS_NO_FIX
    )


def _is_usable(message: SensorMessage) -> bool:
    if isinstance(message, GeoFix):
        return is_usable_fix(message)
    if isinstance(message, VideoPacket):
        return is_video_keyframe(message.data, message.format)
    if isinstance(message, RawImage):
        last_row = message.step * (message.height - 1)
        return min(message.width, message.height) > 0 and len(message.data) > last_row
    return len(message.data) > 0


@dataclass(frozen=True, slots=True)
class SensorSample:
    topic: str
    log_time_ns: int
    message: SensorMessage


class SensorSampler:
    """Samples ``topics`` of an open recording; topics that can't be decoded are left out.

    ``start_ns`` and ``end_ns`` are the recording's time bounds, if the chunks' can't be trusted.
    """

    def __init__(
        self,
        recording: McapFile,
        topics: Collection[str],
        *,
        start_ns: int = 0,
        end_ns: int = sys.maxsize,
    ) -> None:
        summary = recording.summary
        assert summary is not None
        self._recording = recording
        self._start_ns = start_ns
        self._end_ns = end_ns
        self._decoders: dict[int, Callable[[bytes | memoryview], SensorMessage]] = {}
        self._topics: dict[int, str] = {}
        for channel in summary.channels.values():
            if channel.topic not in topics:
                continue
            try:
                decoder = create_sensor_decoder(
                    channel.message_encoding, summary.schemas.get(channel.schema_id)
                )
            except ValueError:
                continue  # a damaged schema; the other topics can still be shown
            if decoder is not None:
                self._decoders[channel.id] = decoder
                self._topics[channel.id] = channel.topic
        counts = {} if summary.statistics is None else summary.statistics.channel_message_counts
        self._messages_per_topic = max(
            (counts.get(channel_id, 0) for channel_id in self._decoders), default=0
        )
        # Without chunks, or indexes in them, only reading everything tells what there is.
        self._is_indexed = any(chunk.message_index_offsets for chunk in summary.chunk_indexes)
        self._chunks = [
            chunk
            for chunk in summary.chunk_indexes
            if any(channel_id in chunk.message_index_offsets for channel_id in self._decoders)
        ]

    @property
    def duration_ns(self) -> int:
        if not self._chunks:
            return 0
        return max(chunk.message_end_time for chunk in self._chunks) - min(
            chunk.message_start_time for chunk in self._chunks
        )

    def sample_every(
        self, interval_ns: int, stop: threading.Event | None = None
    ) -> Iterator[SensorSample]:
        """Like ``sample``, with about one per ``interval_ns`` and topic, fewer in long gaps."""
        if not self._decoders:
            return iter(())
        if not self._is_indexed:
            return self._read_every(interval_ns, stop)
        if not self._chunks:
            return iter(())
        timeline = _create_timeline(self._chunks, self._start_ns, self._end_ns)
        count = max(1, math.ceil(sum(timeline.weights) / interval_ns))
        if count > self._messages_per_topic:
            # Also when a wrong time makes the recording seem years long.
            return self._read_every(interval_ns, stop)
        return self.sample(count, stop)

    def _read_every(self, interval_ns: int, stop: threading.Event | None) -> Iterator[SensorSample]:
        """Read all messages, and take the first usable one of each topic per ``interval_ns``."""
        messages = self._recording.read_message(
            lambda channel, _schema: channel.id in self._decoders,
            start_time_ns=self._start_ns,
            end_time_ns=self._end_ns + 1,
        )
        taken_ns: dict[str, int] = {}
        for _schema, channel, message in messages:
            if stop is not None and stop.is_set():
                return
            last_ns = taken_ns.get(channel.topic)
            # In both directions, because without an index they come in the order of the file.
            if last_ns is not None and abs(message.log_time - last_ns) < interval_ns:
                continue
            decoded = self._decode(channel.id, message.data)
            if decoded is not None:
                taken_ns[channel.topic] = message.log_time
                yield SensorSample(channel.topic, message.log_time, decoded)

    def _decode(self, channel_id: int, data: bytes | memoryview) -> SensorMessage | None:
        """The message, or None if it can't be used."""
        try:
            decoded = self._decoders[channel_id](data)
            return decoded if _is_usable(decoded) else None
        except Exception:  # noqa: BLE001 - a damaged message must not cost the others
            return None

    def sample(self, count: int, stop: threading.Event | None = None) -> Iterator[SensorSample]:
        """Up to ``count`` samples per topic, spread evenly over time and in time order per topic.

        Each is the first usable message from its time on; for video that is a keyframe.
        Ends early once ``stop`` is set.
        """
        if not self._chunks:
            return
        times_ns = spread_times(self._chunks, count, start_ns=self._start_ns, end_ns=self._end_ns)
        # Topics share a read, and so its decompressed chunk, where they can.
        reads: dict[tuple[int, int], dict[str, deque[int]]] = {}
        for topic in set(self._topics.values()):
            channel_ids = [channel_id for channel_id, name in self._topics.items() if name == topic]
            assigned = assign_times(
                [
                    chunk
                    for chunk in self._chunks
                    if any(channel_id in chunk.message_index_offsets for channel_id in channel_ids)
                ],
                times_ns,
            )
            for index, (chunk, wanted) in enumerate(assigned):
                # The next message, or keyframe, may be in a later chunk.
                end_ns = max(chunk.message_end_time, wanted[-1] + _SEARCH_NS)
                if index + 1 < len(assigned):
                    end_ns = min(end_ns, assigned[index + 1][1][0] - 1)
                reads.setdefault((wanted[0], end_ns), {})[topic] = deque(wanted)

        for (start_ns, end_ns), wanted_by_topic in sorted(reads.items(), key=lambda read: read[0]):
            if stop is not None and stop.is_set():
                return
            yield from self._read(start_ns, end_ns, wanted_by_topic, stop)

    def _read(
        self,
        start_ns: int,
        end_ns: int,
        wanted_by_topic: dict[str, deque[int]],
        stop: threading.Event | None,
    ) -> Iterator[SensorSample]:
        channel_ids = {
            channel_id for channel_id, topic in self._topics.items() if topic in wanted_by_topic
        }
        messages = self._recording.read_message(
            lambda channel, _schema: channel.id in channel_ids,
            start_time_ns=start_ns,
            end_time_ns=end_ns + 1,
        )
        for _schema, channel, message in messages:
            if stop is not None and stop.is_set():
                return
            wanted = wanted_by_topic.get(channel.topic)
            if wanted is None or message.log_time < wanted[0]:
                continue
            decoded = self._decode(channel.id, message.data)
            if decoded is None:
                continue
            while wanted and wanted[0] <= message.log_time:
                wanted.popleft()
            if not wanted:
                del wanted_by_topic[channel.topic]
            yield SensorSample(channel.topic, message.log_time, decoded)
            if not wanted_by_topic:
                return
