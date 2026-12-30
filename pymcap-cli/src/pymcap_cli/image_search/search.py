"""Finds the moments whose pictures match a text or another picture best."""

from __future__ import annotations

import os
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import chain
from typing import TYPE_CHECKING

import numpy as np

from pymcap_cli.image_search.embed import vectors_to_bits
from pymcap_cli.image_search.model import load_centers, normalize
from pymcap_cli.image_search.store import RecordingBits

if TYPE_CHECKING:
    from collections.abc import Collection, Iterable

    from numpy.typing import NDArray

    from pymcap_cli.image_search.store import VectorStore

# Frames that are compared precisely. 1,000 already find 99% of the true best 20 among 4,400 frames.
_CANDIDATES = 5000
# Of those, from one scene. Otherwise a long stop at the right place would crowd out the rest.
_CANDIDATES_PER_SCENE = 10
# Hits closer together show the same scene.
_SCENE_NS = 10_000_000_000
_SCAN_FRAMES = 50_000
# Recordings are held in blocks of at least this many frames: few enough to scan quickly, and small
# enough that adding a recording copies little.
_BLOCK_FRAMES = 50_000
_MAX_THREADS = 8


@dataclass(frozen=True, slots=True)
class ImageHit:
    fingerprint: str
    topic: str
    log_time_ns: int
    score: float
    """Only good for ordering: even a perfect match of a text stays far below 1."""


@dataclass(frozen=True, slots=True)
class _Block:
    recordings: list[RecordingBits]
    bits: NDArray[np.uint64]
    """Of all recordings, one after the other."""


@dataclass(frozen=True, slots=True)
class _Snapshot:
    blocks: list[_Block]
    recordings: list[RecordingBits]
    """Of all blocks."""
    log_times_ns: NDArray[np.int64]
    starts: NDArray[np.int64]
    """The row of each recording's first frame, counted over all blocks."""

    def find_owners(self, rows: NDArray[np.intp]) -> NDArray[np.intp]:
        """The index of the recording of each row."""
        # The last one to start at or before the row; "right" steps over empty recordings.
        return np.searchsorted(self.starts, rows, side="right") - 1


def _create_block(recordings: list[RecordingBits]) -> _Block:
    # Views into one array, so that no recording's bits are held twice.
    bits = np.concatenate([recording.bits for recording in recordings])
    ends = np.cumsum([0, *(len(recording.bits) for recording in recordings)])
    views = [
        RecordingBits(recording.id, recording.fingerprint, bits[start:end], recording.log_times_ns)
        for recording, start, end in zip(recordings, ends[:-1], ends[1:], strict=True)
    ]
    return _Block(views, bits)


def _create_blocks(recordings: Iterable[RecordingBits]) -> list[_Block]:
    blocks: list[_Block] = []
    group: list[RecordingBits] = []
    frames = 0
    for recording in recordings:
        group.append(recording)
        frames += len(recording.bits)
        if frames >= _BLOCK_FRAMES:
            blocks.append(_create_block(group))
            group, frames = [], 0
    if group:
        blocks.append(_create_block(group))
    return blocks


def _create_snapshot(blocks: list[_Block]) -> _Snapshot:
    recordings = [recording for block in blocks for recording in block.recordings]
    ends = np.cumsum([0, *(len(recording.bits) for recording in recordings)], dtype=np.int64)
    log_times_ns = np.concatenate(
        [np.empty(0, np.int64), *(recording.log_times_ns for recording in recordings)]
    )
    return _Snapshot(blocks, recordings, log_times_ns, ends[:-1])


def _count_different_bits(
    bits: NDArray[np.uint64], wanted: NDArray[np.uint64]
) -> NDArray[np.int32]:
    """Per frame, for the whole picture plus its best part."""
    different = np.empty(len(bits), np.int32)
    for start in range(0, len(bits), _SCAN_FRAMES):
        part = np.bitwise_count(bits[start : start + _SCAN_FRAMES] ^ wanted)
        per_crop = part.sum(axis=-1, dtype=np.int32)
        best_part = per_crop[:, 1:].min(axis=1) if per_crop.shape[1] > 1 else per_crop[:, 0]
        different[start : start + _SCAN_FRAMES] = per_crop[:, 0] + best_part
    return different


def _choose_candidates(
    snapshot: _Snapshot, rows: NDArray[np.intp], different: NDArray[np.int32]
) -> NDArray[np.intp]:
    """Up to ``_CANDIDATES`` of ``rows`` that differ least, but only a few of each scene."""
    if len(rows) <= _CANDIDATES:
        return rows
    pool = _CANDIDATES
    while True:
        best = np.argpartition(different, pool)[:pool] if pool < len(rows) else np.arange(len(rows))
        best = rows[best[np.argsort(different[best], kind="stable")]]
        scenes = snapshot.log_times_ns[best] // _SCENE_NS
        owners = snapshot.find_owners(best)
        # Sorted by scene, best first within each: a row is one too many if the one that many places
        # before it is still from the same scene.
        order = np.lexsort((np.arange(len(best)), scenes, owners))
        scenes, owners = scenes[order], owners[order]
        is_kept = np.ones(len(best), bool)
        is_kept[order[_CANDIDATES_PER_SCENE:]] = (
            scenes[_CANDIDATES_PER_SCENE:] != scenes[:-_CANDIDATES_PER_SCENE]
        ) | (owners[_CANDIDATES_PER_SCENE:] != owners[:-_CANDIDATES_PER_SCENE])
        chosen = best[is_kept]
        if len(chosen) >= _CANDIDATES or pool >= len(rows):
            return chosen[:_CANDIDATES]
        pool *= 4


class ImageIndex:
    """Searches a store. Holds 488 bytes per frame in memory, and may be used from any thread."""

    def __init__(self, store: VectorStore) -> None:
        self._store = store
        self._centers = load_centers(store.space)
        self._refresh_lock = threading.Lock()
        self._threads = ThreadPoolExecutor(min(os.cpu_count() or 1, _MAX_THREADS))
        self._snapshot = _create_snapshot([])
        self.refresh()

    def refresh(self) -> None:
        """Take over what was added to and deleted from the store since the last time."""
        with self._refresh_lock:
            stored = self._store.recording_ids()
            known = {recording.id for recording in self._snapshot.recordings}
            if stored == known:
                return
            blocks: list[_Block] = []
            rest: list[RecordingBits] = []
            for block in self._snapshot.blocks:
                kept = [recording for recording in block.recordings if recording.id in stored]
                if len(kept) == len(block.recordings) and len(block.bits) >= _BLOCK_FRAMES:
                    blocks.append(block)
                else:
                    rest += kept
            added = self._store.read_bits(sorted(stored - known))
            self._snapshot = _create_snapshot([*blocks, *_create_blocks(chain(rest, added))])

    def search_text(
        self,
        vector: NDArray[np.float32],
        limit: int,
        *,
        fingerprints: Collection[str] | None = None,
    ) -> list[ImageHit]:
        """The best moments for the vector of a text, the best first, one per scene.

        ``fingerprints`` limits the search to these recordings.
        """
        return self._search(vector, self._centers.text, limit, fingerprints)

    def search_image(
        self,
        vector: NDArray[np.float32],
        limit: int,
        *,
        fingerprints: Collection[str] | None = None,
    ) -> list[ImageHit]:
        """Like ``search_text``, for the vector of a whole picture."""
        return self._search(vector, self._centers.image, limit, fingerprints)

    def _search(
        self,
        vector: NDArray[np.float32],
        center: NDArray[np.float32],
        limit: int,
        fingerprints: Collection[str] | None,
    ) -> list[ImageHit]:
        snapshot = self._snapshot
        wanted = vectors_to_bits(vector, center)
        per_block = self._threads.map(
            lambda block: _count_different_bits(block.bits, wanted), snapshot.blocks
        )
        different = np.concatenate([np.empty(0, np.int32), *per_block])
        rows = np.arange(len(different))
        if fingerprints is not None:
            is_wanted = [recording.fingerprint in fingerprints for recording in snapshot.recordings]
            lengths = [len(recording.bits) for recording in snapshot.recordings]
            rows = rows[np.repeat(np.array(is_wanted, bool), lengths)]
        rows = _choose_candidates(snapshot, rows, different[rows])
        if len(rows) == 0:
            return []

        owners = snapshot.find_owners(rows)
        recordings = [snapshot.recordings[owner] for owner in owners]
        positions = (rows - snapshot.starts[owners]).tolist()
        keys = [
            (recording.id, position)
            for recording, position in zip(recordings, positions, strict=True)
        ]
        found = [
            (recording.fingerprint, frame)
            for recording, frame in zip(recordings, self._store.read_frames(keys), strict=True)
            if frame is not None
        ]
        if not found:
            return []
        precise = normalize(np.stack([frame.vectors for _, frame in found]).astype(np.float32))
        per_crop = precise @ vector
        best_part = per_crop[:, 1:].max(axis=1) if per_crop.shape[1] > 1 else per_crop[:, 0]
        scores = (per_crop[:, 0] + best_part) / 2

        hits: list[ImageHit] = []
        for row in np.argsort(-scores, kind="stable"):
            if len(hits) == limit:
                break
            fingerprint, frame = found[row]
            if any(
                hit.fingerprint == fingerprint
                and abs(hit.log_time_ns - frame.log_time_ns) < _SCENE_NS
                for hit in hits
            ):
                continue
            hits.append(ImageHit(fingerprint, frame.topic, frame.log_time_ns, float(scores[row])))
        return hits
