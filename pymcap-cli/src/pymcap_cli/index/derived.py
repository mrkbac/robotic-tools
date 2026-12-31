"""What was derived from each recording, such as previews.

Rows belong to a file's bytes, not to its path, so moved and copied files keep them.
There is no queue: work to do is a file whose row is missing or has an older version.
Bulky results are files next to the database; a row holds only their description.
"""

from __future__ import annotations

import json
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, TypeAlias

from pymcap_cli.index.db import SQLITE_MAX_INT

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
class TopicSchema:
    topic: str
    schema: str


@dataclass(frozen=True, slots=True)
class ContentSummary:
    """Recordings of one robot share the ``topics`` object."""

    topics: tuple[TopicSchema, ...]
    message_count: int
    start_time_ns: int | None
    end_time_ns: int | None


def lookup_files(
    conn: sqlite3.Connection, paths: Iterable[str], kind: str
) -> dict[str, IndexedFile]:
    """The indexed files among the absolute ``paths``, with their state of ``kind``."""
    rows = conn.execute(
        """SELECT f.abs_path, f.size_bytes, f.mtime_ns, f.file_fingerprint,
                  f.content_id,
                  COALESCE(c.sane_message_start_time_ns, c.message_start_time_ns),
                  d.version, d.error IS NOT NULL, d.updated_at_ns
             FROM current_file f
             LEFT JOIN content c ON c.id = f.content_id
             LEFT JOIN derived d ON d.file_fingerprint = f.file_fingerprint AND d.kind = ?
            WHERE f.abs_path IN (SELECT value FROM json_each(?))""",
        (kind, json.dumps(list(paths))),
    )
    files: dict[str, IndexedFile] = {}
    for path, size, mtime, fingerprint, content_id, start, *derived in rows:
        content = None if content_id is None else IndexedContent(content_id, start)
        version, has_error, updated_at = derived
        state = None if version is None else DerivedState(version, bool(has_error), updated_at)
        files[path] = IndexedFile(size, mtime, fingerprint, content, state)
    return files


def load_summaries(
    conn: sqlite3.Connection, content_ids: Iterable[int]
) -> dict[int, ContentSummary]:
    """Topics and times of recordings; times before 2000 are left out where there are others.

    A time that was too large for the database is None.
    """
    ids = (json.dumps(list(content_ids)),)
    topics = _load_topic_sets(conn, ids)
    rows = conn.execute(
        """SELECT id, message_count,
                  NULLIF(COALESCE(sane_message_start_time_ns, message_start_time_ns), ?),
                  NULLIF(COALESCE(sane_message_end_time_ns, message_end_time_ns), ?)
             FROM content WHERE id IN (SELECT value FROM json_each(?))""",
        (SQLITE_MAX_INT, SQLITE_MAX_INT, *ids),
    )
    return {
        content_id: ContentSummary(topics.get(content_id, ()), count, start, end)
        for content_id, count, start, end in rows
    }


def _load_topic_sets(
    conn: sqlite3.Connection, ids: tuple[str]
) -> dict[int, tuple[TopicSchema, ...]]:
    signatures: dict[int, str] = dict(
        conn.execute(
            """SELECT content_id, group_concat(channel_signature_id) FROM content_channel
                WHERE content_id IN (SELECT value FROM json_each(?)) GROUP BY content_id""",
            ids,
        )
    )
    used = {int(signature) for group in set(signatures.values()) for signature in group.split(",")}
    channels = {
        signature: (topic, schema)
        for signature, topic, schema in conn.execute(
            """SELECT cs.id, t.name, COALESCE(s.name, '') FROM channel_signature cs
                 JOIN topic t ON t.id = cs.topic_id
                 LEFT JOIN schema s ON s.id = cs.schema_id
                WHERE cs.id IN (SELECT value FROM json_each(?))""",
            (json.dumps(list(used)),),
        )
    }
    topic_sets: dict[tuple[TopicSchema, ...], tuple[TopicSchema, ...]] = {}
    by_signatures: dict[str, tuple[TopicSchema, ...]] = {}
    for group in set(signatures.values()):
        schemas: dict[str, str] = {}
        for signature in group.split(","):
            topic, schema = channels[int(signature)]
            schemas[topic] = _merge_schemas(schemas.get(topic, schema), schema)
        topics = tuple(TopicSchema(topic, schemas[topic]) for topic in sorted(schemas))
        by_signatures[group] = topic_sets.setdefault(topics, topics)
    return {content_id: by_signatures[group] for content_id, group in signatures.items()}


def _merge_schemas(first: str, second: str) -> str:
    return first if first == second else "(multiple)"


def load_topic_counts(conn: sqlite3.Connection, content_id: int) -> dict[TopicSchema, int | None]:
    """The topics of one recording with their message counts, where the file has them."""
    schemas: dict[str, str] = {}
    counts: dict[str, int | None] = {}
    for topic, schema, count in conn.execute(
        """SELECT t.name, COALESCE(s.name, ''), cc.message_count
             FROM content_channel cc
             JOIN channel_signature cs ON cs.id = cc.channel_signature_id
             JOIN topic t ON t.id = cs.topic_id
             LEFT JOIN schema s ON s.id = cs.schema_id
            WHERE cc.content_id = ?""",
        (content_id,),
    ):
        schemas[topic] = _merge_schemas(schemas.get(topic, schema), schema)
        previous = counts.get(topic)
        counts[topic] = previous if count is None else count + (previous or 0)
    return {TopicSchema(topic, schemas[topic]): counts[topic] for topic in sorted(schemas)}


def record_derived(
    conn: sqlite3.Connection,
    fingerprint: str,
    kind: str,
    version: int,
    result: Mapping[str, JsonValue] | Exception,
) -> None:
    """Save the outcome for one recording; an exception is saved as its error.

    An error never replaces what a newer version made.
    """
    if isinstance(result, Exception):
        error, fields = f"{type(result).__name__}: {result}", None
    else:
        error, fields = None, json.dumps(result, separators=(",", ":"))
    conn.execute(
        """INSERT INTO derived
             (file_fingerprint, kind, version, error, fields_json, updated_at_ns)
           VALUES (?, ?, ?, ?, ?, ?)
           ON CONFLICT (file_fingerprint, kind) DO UPDATE
             SET version = excluded.version, error = excluded.error,
                 fields_json = excluded.fields_json, updated_at_ns = excluded.updated_at_ns
           WHERE excluded.error IS NULL OR derived.error IS NOT NULL
              OR excluded.version >= derived.version""",
        (fingerprint, kind, version, error, fields, time.time_ns()),
    )


def load_derived_version(conn: sqlite3.Connection, fingerprint: str, kind: str) -> int | None:
    """The version of the saved result, or None without one or when it is an error."""
    row = conn.execute(
        "SELECT version FROM derived WHERE file_fingerprint = ? AND kind = ? AND error IS NULL",
        (fingerprint, kind),
    ).fetchone()
    return None if row is None else row[0]


def load_derived_fields(
    conn: sqlite3.Connection, fingerprints: Iterable[str], kind: str, part: str
) -> dict[str, dict[str, JsonValue]]:
    """The object at the key ``part`` of each saved result."""
    rows = conn.execute(
        """SELECT file_fingerprint, json_extract(fields_json, ?) FROM derived
            WHERE fields_json IS NOT NULL AND kind = ?
              AND file_fingerprint IN (SELECT value FROM json_each(?))""",
        (f"$.{part}", kind, json.dumps(list(fingerprints))),
    )
    return {fingerprint: json.loads(text) for fingerprint, text in rows if text is not None}


def load_derived_fingerprints(conn: sqlite3.Connection, kind: str) -> set[str]:
    rows = conn.execute("SELECT file_fingerprint FROM derived WHERE kind = ?", (kind,))
    return {fingerprint for (fingerprint,) in rows}


def find_abandoned(conn: sqlite3.Connection, kind: str, gone_before_ns: int) -> list[str]:
    """Those with a result of ``kind`` that is older than that time, as is the last file's end."""
    rows = conn.execute(
        """SELECT d.file_fingerprint FROM derived d
            WHERE d.kind = ? AND d.updated_at_ns < ? AND NOT EXISTS (
              SELECT 1 FROM file_observation seen
               WHERE seen.file_fingerprint = d.file_fingerprint AND NOT EXISTS (
                 SELECT 1 FROM file_observation later
                  WHERE later.file_path_id = seen.file_path_id AND later.id > seen.id
                    AND later.file_fingerprint <> seen.file_fingerprint
                    -- An existing file that couldn't be read has no fingerprint, either.
                    AND (later.is_deleted OR later.file_fingerprint <> '')
                    AND later.observed_at_ns < ?))""",
        (kind, gone_before_ns, gone_before_ns),
    )
    return [fingerprint for (fingerprint,) in rows]


def forget_derived(conn: sqlite3.Connection, fingerprint: str, kind: str) -> None:
    conn.execute("DELETE FROM derived WHERE file_fingerprint = ? AND kind = ?", (fingerprint, kind))
