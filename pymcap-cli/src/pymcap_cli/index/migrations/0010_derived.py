"""V10 schema - remember what was derived from each recording, such as previews."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import sqlite3

description = "add the state of data derived from recordings"


def apply(conn: sqlite3.Connection) -> None:
    """Add one row per recording content and kind of derived data."""
    conn.execute(
        """CREATE TABLE derived (
             content_id    INTEGER NOT NULL REFERENCES content(id),
             kind          TEXT    NOT NULL,
             version       INTEGER NOT NULL,
             error         TEXT,
             fields_json   TEXT,
             updated_at_ns INTEGER NOT NULL,
             PRIMARY KEY (content_id, kind),
             CHECK ((error IS NULL) <> (fields_json IS NULL))
           ) STRICT"""
    )
