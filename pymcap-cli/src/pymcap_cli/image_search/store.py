"""Keeps the vectors of all recordings in one SQLite database."""

from __future__ import annotations

import secrets
import sqlite3
import time
from contextlib import closing
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Sequence
    from pathlib import Path

    from numpy.typing import NDArray

    from pymcap_cli.image_search.space import VectorSpace

_WAL_ATTEMPTS = 100
_WAL_RETRY_SECONDS = 0.1

# The tables' version, kept in the file as user_version. Vectors can be made again, so a new layout
# may simply drop the old tables.
_SCHEMA_VERSION = 1

# A recording's 1-bit vectors are one value, and so are its log times, because searching holds them
# all in memory. The precise vectors are read only for the best frames.
# Ids are random and never used twice, also not in a file that was deleted and made again: an open
# index knows recordings by them.
_SCHEMA = """
CREATE TABLE IF NOT EXISTS recording (
    id INTEGER PRIMARY KEY,
    model TEXT NOT NULL,
    fingerprint TEXT NOT NULL,
    version INTEGER NOT NULL,
    bits BLOB NOT NULL,
    log_times_ns BLOB NOT NULL,
    UNIQUE (fingerprint, model)
);
CREATE TABLE IF NOT EXISTS frame (
    recording_id INTEGER NOT NULL REFERENCES recording (id) ON DELETE CASCADE,
    position INTEGER NOT NULL,
    topic TEXT NOT NULL,
    log_time_ns INTEGER NOT NULL,
    vectors BLOB NOT NULL,
    PRIMARY KEY (recording_id, position)
);
"""


@dataclass(frozen=True, slots=True)
class FrameVectors:
    topic: str
    log_time_ns: int
    vectors: NDArray[np.int8]
    """(crops, dimensions); each row is scaled to use the full range."""


@dataclass(frozen=True, slots=True)
class RecordingVectors:
    """The frames of one recording, and ``bits``: (frames, crops, bit words) of the same frames."""

    frames: Sequence[FrameVectors]
    bits: NDArray[np.uint64]


@dataclass(frozen=True, slots=True)
class RecordingBits:
    id: int
    fingerprint: str
    bits: NDArray[np.uint64]
    log_times_ns: NDArray[np.int64]


def _enable_wal(db: sqlite3.Connection) -> None:
    # Two processes that create the file at once get "locked" here without SQLite waiting for it.
    for attempt in range(1, _WAL_ATTEMPTS + 1):
        try:
            db.execute("PRAGMA journal_mode=WAL")
        except sqlite3.OperationalError as exc:
            if "locked" not in str(exc) or attempt == _WAL_ATTEMPTS:
                raise
            time.sleep(_WAL_RETRY_SECONDS)
        else:
            return


class VectorStore:
    """The vectors of one space, by file fingerprint, so a moved or renamed recording keeps them.

    Only for local disks: SQLite's write-ahead log does not work on network drives. Methods may be
    called from any thread, and other processes may use the same file. Raises sqlite3.Error if the
    file can't be used, such as one that a newer version made.
    """

    def __init__(self, path: Path, space: VectorSpace) -> None:
        self.space = space
        self._path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as db:
            _enable_wal(db)
            (version,) = db.execute("PRAGMA user_version").fetchone()
            if version > _SCHEMA_VERSION:
                raise sqlite3.DatabaseError("made by a newer pymcap-cli")
            db.executescript(f"{_SCHEMA} PRAGMA user_version = {_SCHEMA_VERSION};")

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self._path, timeout=30)
        db.execute("PRAGMA foreign_keys=ON")
        return db

    def versions(self) -> dict[str, int]:
        """What ``put`` got for each recording with this model, also for those without a frame."""
        with closing(self._connect()) as db:
            rows = db.execute(
                "SELECT fingerprint, version FROM recording WHERE model = ?", (self.space.name,)
            )
            return dict(rows)

    def put(self, fingerprint: str, recording: RecordingVectors, version: int) -> None:
        """Store all of a recording at once, replacing what was there.

        ``version`` tells how the frames were chosen, so that a newer way can replace them. An
        older one, such as of a server that was not updated yet, leaves them alone.

        Vectors of other models stay, because another version of pymcap-cli may use them.
        """
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")  # so that nothing comes between the check and the rest
            is_newer_there = db.execute(
                "SELECT 1 FROM recording WHERE fingerprint = ? AND model = ? AND version > ?",
                (fingerprint, self.space.name, version),
            ).fetchone()
            if is_newer_there:
                return
            self._delete(db, fingerprint)
            log_times_ns = np.array([frame.log_time_ns for frame in recording.frames], "<i8")
            recording_id = secrets.randbits(63)
            db.execute(
                "INSERT INTO recording (id, model, fingerprint, version, bits, log_times_ns)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                (
                    recording_id,
                    self.space.name,
                    fingerprint,
                    version,
                    recording.bits.astype("<u8").tobytes(),
                    log_times_ns.tobytes(),
                ),
            )
            db.executemany(
                "INSERT INTO frame VALUES (?, ?, ?, ?, ?)",
                (
                    (recording_id, position, f.topic, f.log_time_ns, f.vectors.tobytes())
                    for position, f in enumerate(recording.frames)
                ),
            )

    def delete(self, fingerprint: str) -> None:
        with closing(self._connect()) as db, db:
            self._delete(db, fingerprint)

    def _delete(self, db: sqlite3.Connection, fingerprint: str) -> None:
        db.execute(
            "DELETE FROM recording WHERE fingerprint = ? AND model = ?",
            (fingerprint, self.space.name),
        )

    def recording_ids(self) -> set[int]:
        with closing(self._connect()) as db:
            rows = db.execute("SELECT id FROM recording WHERE model = ?", (self.space.name,))
            return {recording_id for (recording_id,) in rows}

    def read_bits(self, recording_ids: Iterable[int]) -> Iterator[RecordingBits]:
        """Leaves out the ids that no longer exist."""
        with closing(self._connect()) as db:
            for recording_id in recording_ids:
                row = db.execute(
                    "SELECT fingerprint, bits, log_times_ns FROM recording WHERE id = ?",
                    (recording_id,),
                ).fetchone()
                if row is not None:
                    bits = np.frombuffer(row[1], "<u8").reshape(
                        -1, self.space.crops, self.space.bit_words
                    )
                    log_times_ns = np.frombuffer(row[2], "<i8")
                    yield RecordingBits(recording_id, row[0], bits, log_times_ns)

    def read_frames(self, keys: Sequence[tuple[int, int]]) -> list[FrameVectors | None]:
        """The frames at (recording id, position); None for those deleted meanwhile."""
        frames: list[FrameVectors | None] = []
        with closing(self._connect()) as db:
            for key in keys:
                row = db.execute(
                    "SELECT topic, log_time_ns, vectors FROM frame"
                    " WHERE recording_id = ? AND position = ?",
                    key,
                ).fetchone()
                if row is None:
                    frames.append(None)
                    continue
                vectors = np.frombuffer(row[2], np.int8).reshape(
                    self.space.crops, self.space.dimensions
                )
                frames.append(FrameVectors(row[0], row[1], vectors))
        return frames
