"""Read single camera frames and GPS fixes spread over a recording.

Only the chunks that hold a sample are decompressed, and a few more for video, so the number of
samples, not the recording's size, bounds the cost.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING

from pymcap_cli.core.sensor_decoder import (
    GeoFix,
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
# How far past its time a sample may be; encoders usually place a keyframe every 1 to 3 s.
_SEARCH_NS = 4_000_000_000
_STATUS_NO_FIX = -1


def sample_count(duration_ns: int) -> int:
    """One sample per ``SAMPLE_INTERVAL_NS`` of recording, within ``[MIN, MAX]_SAMPLES``."""
    return min(MAX_SAMPLES, max(MIN_SAMPLES, math.floor(duration_ns / SAMPLE_INTERVAL_NS + 0.5)))


def assign_times(
    chunks: Sequence[ChunkIndex], times_ns: Sequence[int]
) -> list[tuple[ChunkIndex, list[int]]]:
    """Give each of the ascending ``times_ns`` to the chunk that has it, or else to the next."""
    remaining = iter(sorted(chunks, key=lambda chunk: chunk.message_start_time))
    chunk = next(remaining, None)
    assigned: list[tuple[ChunkIndex, list[int]]] = []
    for time_ns in times_ns:
        while chunk is not None and chunk.message_end_time < time_ns:
            chunk = next(remaining, None)
        if chunk is None:
            break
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
    return len(message.data) > 0


@dataclass(frozen=True, slots=True)
class SensorSample:
    topic: str
    log_time_ns: int
    message: SensorMessage


class SensorSampler:
    """Samples ``topics`` of an open recording; topics that can't be decoded are left out.

    Only messages from ``start_ns`` to ``end_ns``, both inclusive, are used, so that a message
    with a wrong time can't stretch the range the samples are spread over.
    """

    def __init__(
        self, recording: McapFile, topics: Collection[str], *, start_ns: int, end_ns: int
    ) -> None:
        summary = recording.summary
        assert summary is not None
        self._recording = recording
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
        self._chunks = [
            chunk
            for chunk in summary.chunk_indexes
            if chunk.message_end_time >= start_ns
            and chunk.message_start_time <= end_ns
            and any(channel_id in chunk.message_index_offsets for channel_id in self._decoders)
        ]
        first_ns = min((chunk.message_start_time for chunk in self._chunks), default=start_ns)
        last_ns = max((chunk.message_end_time for chunk in self._chunks), default=start_ns)
        self._start_ns = max(start_ns, first_ns)
        self._end_ns = min(end_ns, last_ns)

    @property
    def duration_ns(self) -> int:
        return self._end_ns - self._start_ns

    def sample(self, count: int, stop: threading.Event | None = None) -> Iterator[SensorSample]:
        """Up to ``count`` samples per topic, spread evenly over time and in time order per topic.

        Each is the first usable message from its time on; for video that is a keyframe.
        Ends early once ``stop`` is set.
        """
        times_ns = [self._start_ns + index * self.duration_ns // count for index in range(count)]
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
            for chunk, wanted in assigned:
                # The next message, or keyframe, may be in a later chunk.
                end_ns = max(chunk.message_end_time, wanted[-1] + _SEARCH_NS)
                read = (max(chunk.message_start_time, self._start_ns), min(end_ns, self._end_ns))
                reads.setdefault(read, {})[topic] = deque(wanted)

        sampled_ns = dict.fromkeys(self._topics.values(), -1)
        searched_ns = dict.fromkeys(self._topics.values(), -1)  # nothing usable is left up to here
        for (start_ns, end_ns), wanted_by_topic in sorted(reads.items(), key=lambda read: read[0]):
            for topic, wanted in list(wanted_by_topic.items()):
                # Chunks may overlap, and a late sample may already cover this read's times.
                while wanted and wanted[0] <= sampled_ns[topic]:
                    wanted.popleft()
                if not wanted:
                    del wanted_by_topic[topic]
            if not wanted_by_topic:
                continue
            unread_ns = min(searched_ns[topic] for topic in wanted_by_topic) + 1
            for sample in self._read(max(start_ns, unread_ns), end_ns, wanted_by_topic, stop):
                sampled_ns[sample.topic] = searched_ns[sample.topic] = sample.log_time_ns
                yield sample
            if stop is not None and stop.is_set():
                return
            for topic in wanted_by_topic:  # those that found too little
                searched_ns[topic] = max(searched_ns[topic], end_ns)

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
            try:
                decoded = self._decoders[channel.id](message.data)
            except ValueError:
                continue
            if not _is_usable(decoded):
                continue
            while wanted and wanted[0] <= message.log_time:
                wanted.popleft()
            if not wanted:
                del wanted_by_topic[channel.topic]
            yield SensorSample(channel.topic, message.log_time, decoded)
            if not wanted_by_topic:
                return
