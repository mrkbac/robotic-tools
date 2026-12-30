"""What was derived from each recording, such as previews.

Rows belong to a file's bytes, not to its path, so moved and copied files keep them.
There is no queue: work to do is a file whose row is missing or has an older version.
Bulky results are files next to the database; a row holds only their description.
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, TypeAlias

if TYPE_CHECKING:
    import sqlite3
    from collections.abc import Iterable

JsonValue: TypeAlias = (
    str | int | float | bool | None | Sequence["JsonValue"] | Mapping[str, "JsonValue"]
)


@dataclass(frozen=True, slots=True)
class IndexedContent:
    """A summary, which files with different messages can share."""

    id: int
    summary_fingerprint: str
    start_time_ns: int


@dataclass(frozen=True, slots=True)
class DerivedState:
    version: int
    has_error: bool
    updated_at_ns: int


@dataclass(frozen=True, slots=True)
class IndexedFile:
    """The last scan of a file; ``content`` is None when it had no readable summary."""

    size_bytes: int
    mtime_ns: int
    fingerprint: str
    content: IndexedContent | None
    derived: DerivedState | None


@dataclass(frozen=True, slots=True)
class ContentSummary:
    topics: list[dict[str, JsonValue]]
    message_count: int
    start_time_ns: int
    end_time_ns: int


def lookup_files(
    conn: sqlite3.Connection, paths: Iterable[str], kind: str
) -> dict[str, IndexedFile]:
    """The indexed files among the absolute ``paths``, with their state of ``kind``."""
    rows = conn.execute(
        """SELECT f.abs_path, f.size_bytes, f.mtime_ns, f.file_fingerprint,
                  f.content_id, f.summary_fingerprint,
                  COALESCE(c.sane_message_start_time_ns, c.message_start_time_ns),
                  d.version, d.error IS NOT NULL, d.updated_at_ns
             FROM current_file f
             LEFT JOIN content c ON c.id = f.content_id
             LEFT JOIN derived d ON d.file_fingerprint = f.file_fingerprint AND d.kind = ?
            WHERE f.abs_path IN (SELECT value FROM json_each(?))""",
        (kind, json.dumps(list(paths))),
    )
    files: dict[str, IndexedFile] = {}
    for path, size, mtime, fingerprint, content_id, summary, start, *derived in rows:
        content = None if content_id is None else IndexedContent(content_id, summary, start)
        version, has_error, updated_at = derived
        state = None if version is None else DerivedState(version, bool(has_error), updated_at)
        files[path] = IndexedFile(size, mtime, fingerprint, content, state)
    return files


def load_summaries(
    conn: sqlite3.Connection, content_ids: Iterable[int]
) -> dict[int, ContentSummary]:
    """Topics and times of recordings; times before 2000 are left out where there are others."""
    ids = (json.dumps(list(content_ids)),)
    topics: defaultdict[int, dict[str, dict[str, JsonValue]]] = defaultdict(dict)
    for content_id, name, schema, count in conn.execute(
        """SELECT cc.content_id, t.name, COALESCE(s.name, ''), cc.message_count
             FROM content_channel cc
             JOIN channel_signature cs ON cs.id = cc.channel_signature_id
             JOIN topic t ON t.id = cs.topic_id
             LEFT JOIN schema s ON s.id = cs.schema_id
            WHERE cc.content_id IN (SELECT value FROM json_each(?))
            ORDER BY t.name""",
        ids,
    ):
        topic = topics[content_id].setdefault(name, {"name": name, "schema": schema})
        if topic["schema"] != schema:
            topic["schema"] = "(multiple)"
        if count is not None:
            messages = topic.get("messages", 0)
            assert isinstance(messages, int)
            topic["messages"] = messages + count
    rows = conn.execute(
        """SELECT id, message_count,
                  COALESCE(sane_message_start_time_ns, message_start_time_ns),
                  COALESCE(sane_message_end_time_ns, message_end_time_ns)
             FROM content WHERE id IN (SELECT value FROM json_each(?))""",
        ids,
    )
    return {
        content_id: ContentSummary(list(topics[content_id].values()), count, start, end)
        for content_id, count, start, end in rows
    }


def record_derived(
    conn: sqlite3.Connection,
    fingerprint: str,
    kind: str,
    version: int,
    result: Mapping[str, JsonValue] | Exception,
) -> None:
    """Save the outcome for one recording; an exception is saved as its error."""
    if isinstance(result, Exception):
        error, fields = f"{type(result).__name__}: {result}", None
    else:
        error, fields = None, json.dumps(result, separators=(",", ":"))
    conn.execute(
        "INSERT OR REPLACE INTO derived"
        "(file_fingerprint, kind, version, error, fields_json, updated_at_ns) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        (fingerprint, kind, version, error, fields, time.time_ns()),
    )


def load_derived_fields(
    conn: sqlite3.Connection, fingerprints: Iterable[str], kind: str
) -> dict[str, dict[str, JsonValue]]:
    rows = conn.execute(
        """SELECT file_fingerprint, fields_json FROM derived
            WHERE fields_json IS NOT NULL AND kind = ?
              AND file_fingerprint IN (SELECT value FROM json_each(?))""",
        (kind, json.dumps(list(fingerprints))),
    )
    return {fingerprint: json.loads(text) for fingerprint, text in rows}


def find_abandoned(conn: sqlite3.Connection, kind: str, gone_before_ns: int) -> list[str]:
    """The fingerprints with a result of ``kind`` whose last file was gone before that time."""
    rows = conn.execute(
        """SELECT d.file_fingerprint FROM derived d
            WHERE d.kind = ? AND NOT EXISTS (
              SELECT 1 FROM file_observation seen
               WHERE seen.file_fingerprint = d.file_fingerprint AND NOT EXISTS (
                 SELECT 1 FROM file_observation later
                  WHERE later.file_path_id = seen.file_path_id AND later.id > seen.id
                    AND later.file_fingerprint <> seen.file_fingerprint
                    -- An existing file that couldn't be read has no fingerprint, either.
                    AND (later.is_deleted OR later.file_fingerprint <> '')
                    AND later.observed_at_ns < ?))""",
        (kind, gone_before_ns),
    )
    return [fingerprint for (fingerprint,) in rows]


def forget_derived(conn: sqlite3.Connection, fingerprint: str, kind: str) -> None:
    conn.execute("DELETE FROM derived WHERE file_fingerprint = ? AND kind = ?", (fingerprint, kind))
