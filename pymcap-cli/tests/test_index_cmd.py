"""CLI smoke tests for `pymcap-cli index`."""

from __future__ import annotations

import io
import json as _json
import os
import sqlite3
from contextlib import redirect_stdout
from io import BytesIO
from pathlib import Path
from typing import Literal

from pymcap_cli.cmd.index import index_app
from pymcap_cli.cmd.index._helpers import (
    _MAX_PLAUSIBLE_DURATION_NS,
    SANE_EPOCH_NS,
    _format_compression_cell,
    _format_duration_ns,
    _format_ts_ns,
    _path_prefix_where,
    _safe_duration_ns,
)
from pymcap_cli.cmd.index.duplicates_cmd import duplicates_cmd
from pymcap_cli.cmd.index.errors_cmd import errors_cmd
from pymcap_cli.cmd.index.info_cmd import info_cmd
from pymcap_cli.cmd.index.query_cmd import query_cmd
from pymcap_cli.cmd.index.scan_cmd import scan_cmd
from pymcap_cli.cmd.index.schemas_cmd import schemas_cmd
from pymcap_cli.cmd.index.sessions_cmd import sessions_cmd
from pymcap_cli.cmd.index.status_cmd import status_cmd
from pymcap_cli.cmd.index.timeline_cmd import timeline_cmd
from pymcap_cli.cmd.index.topics_cmd import topics_cmd
from pymcap_cli.cmd.index.tree_cmd import _build_path_tree
from pymcap_cli.index.db import CURRENT_SCHEMA_VERSION, open_db
from rich.text import Text
from small_mcap import CompressionType, McapWriter

from tests.fixtures.mcap_generator import create_multi_topic_mcap, create_simple_mcap

QuerySort = Literal[
    "discovered",
    "observed",
    "modified",
    "path",
    "start",
    "end",
    "size",
    "messages",
    "duration",
]


def test_tree_build_aggregates_stats() -> None:
    root = _build_path_tree(
        [
            (
                "/root/a/rec.mcap",
                100,
                10,
                42,
                SANE_EPOCH_NS,
                SANE_EPOCH_NS + 1,
            )
        ],
        "/root",
        channel_masks={42: 0b1011},
    )

    assert root.file_count == 1
    assert root.size_bytes == 100
    assert root.message_count == 10
    assert root.channel_mask == 0b1011
    assert root.channel_mask.bit_count() == 3
    assert root.duration_ns == 1
    child = root.children["a"]
    assert child.file_count == 1
    assert child.message_count == 10
    assert child.channel_mask == 0b1011


def _seed(tmp_path: Path) -> Path:
    p = tmp_path / "rec.mcap"
    p.write_bytes(create_multi_topic_mcap(["/foo", "/bar"], messages_per_topic=5))
    return p


def test_scan_status_query_roundtrip(tmp_path: Path) -> None:
    _seed(tmp_path)
    db = tmp_path / "index.sqlite"

    assert scan_cmd(tmp_path, db=db) == 0
    assert status_cmd(tmp_path, db=db) == 0
    assert query_cmd(topic="/foo", db=db) == 0


def test_scan_cmd_read_message_indexes_populates_channel_metrics(tmp_path: Path) -> None:
    _seed(tmp_path)
    db = tmp_path / "index.sqlite"
    db_with_indexes = tmp_path / "index-with-message-indexes.sqlite"

    assert scan_cmd(tmp_path, db=db) == 0
    with open_db(db) as conn:
        default_rows = conn.execute(
            "SELECT uncompressed_size_bytes, message_start_time_ns, "
            "       message_end_time_ns, distribution_blob "
            "FROM content_channel"
        ).fetchall()
        assert default_rows
        assert all(row == (None, None, None, None) for row in default_rows)

    assert scan_cmd(tmp_path, db=db_with_indexes, read_message_indexes=True) == 0
    with open_db(db_with_indexes) as conn:
        indexed_rows = conn.execute(
            "SELECT uncompressed_size_bytes, message_start_time_ns, "
            "       message_end_time_ns, distribution_blob "
            "FROM content_channel"
        ).fetchall()
        assert indexed_rows
        for size_bytes, start_ns, end_ns, distribution_blob in indexed_rows:
            assert isinstance(size_bytes, int)
            assert isinstance(start_ns, int)
            assert isinstance(end_ns, int)
            assert distribution_blob is not None


def test_status_handles_extensionless_db_path(tmp_path: Path) -> None:
    _seed(tmp_path)
    db = tmp_path / "index"

    assert scan_cmd(tmp_path, db=db) == 0
    assert status_cmd(tmp_path, db=db) == 0


def test_status_shows_user_version(tmp_path: Path) -> None:
    _seed(tmp_path)
    db = tmp_path / "index.sqlite"
    assert scan_cmd(tmp_path, db=db) == 0

    rc, output = _capture_stdout(lambda: status_cmd(tmp_path, db=db))

    assert rc == 0
    assert "User version" in output
    assert str(CURRENT_SCHEMA_VERSION) in output


def test_status_allows_older_user_version(tmp_path: Path) -> None:
    _seed(tmp_path)
    db = tmp_path / "index.sqlite"
    assert scan_cmd(tmp_path, db=db) == 0
    raw = sqlite3.connect(db)
    try:
        raw.execute(f"PRAGMA user_version = {CURRENT_SCHEMA_VERSION - 1}")
    finally:
        raw.close()

    rc, output = _capture_stdout(lambda: status_cmd(tmp_path, db=db))

    assert rc == 0
    assert "User version" in output
    assert "older than this CLI" in output


def test_status_allows_newer_user_version(tmp_path: Path) -> None:
    _seed(tmp_path)
    db = tmp_path / "index.sqlite"
    assert scan_cmd(tmp_path, db=db) == 0
    raw = sqlite3.connect(db)
    try:
        raw.execute(f"PRAGMA user_version = {CURRENT_SCHEMA_VERSION + 1}")
    finally:
        raw.close()

    rc, output = _capture_stdout(lambda: status_cmd(tmp_path, db=db))

    assert rc == 0
    assert "User version" in output
    assert "newer than this CLI" in output


def test_status_reports_unavailable_metrics_for_partial_schema(tmp_path: Path) -> None:
    db = tmp_path / "partial.sqlite"
    raw = sqlite3.connect(db)
    try:
        raw.execute("PRAGMA user_version = 999")
        raw.execute("CREATE TABLE content(content_id INTEGER PRIMARY KEY)")
    finally:
        raw.close()

    rc, output = _capture_stdout(lambda: status_cmd(db=db))

    assert rc == 0
    assert "User version" in output
    assert "unavailable" in output
    assert "Warnings" in output


def test_status_without_db_errors(tmp_path: Path) -> None:
    missing = tmp_path / "no.sqlite"
    assert status_cmd(tmp_path, db=missing) == 1


def test_query_without_db_errors(tmp_path: Path) -> None:
    missing = tmp_path / "no.sqlite"
    assert query_cmd(topic="/foo", db=missing) == 1


def test_scan_missing_folder_errors(tmp_path: Path) -> None:
    assert scan_cmd(tmp_path / "missing", db=tmp_path / "index.sqlite") == 1


def test_path_prefix_filter_does_not_match_sibling_prefix(tmp_path: Path) -> None:
    folder = tmp_path / "foo"
    where, params = _path_prefix_where(folder)

    expected_prefix = str(folder.resolve()) + os.sep
    expected_upper = expected_prefix[:-1] + chr(ord(expected_prefix[-1]) + 1)
    assert where == "WHERE (abs_path = ? OR (abs_path >= ? AND abs_path < ?))"
    assert params == (str(folder.resolve()), expected_prefix, expected_upper)
    _exact, lower, upper = params
    assert lower <= str((folder / "rec.mcap").resolve()) < upper
    assert not (lower <= str((tmp_path / "foobar" / "rec.mcap").resolve()) < upper)


def test_path_prefix_filter_handles_filesystem_root() -> None:
    _where, params = _path_prefix_where(Path(os.sep))

    root = str(Path(os.sep).resolve())
    root_upper = root[:-1] + chr(ord(root[-1]) + 1)
    assert params == (root, root, root_upper)


def test_format_ts_ns_zero_returns_dash() -> None:
    assert _format_ts_ns(0) == "-"
    assert _format_ts_ns(None) == "-"


def test_format_ts_ns_formats_utc() -> None:
    # 2024-01-02T03:04:05Z in nanoseconds. _format_ts_ns now returns rich
    # markup with per-segment colors, so strip markup before comparing.
    ns = 1_704_164_645_000_000_000
    assert Text.from_markup(_format_ts_ns(ns)).plain == "2024-01-02 03:04:05"


def test_safe_duration_ns_rejects_implausible_span() -> None:
    """``_safe_duration_ns`` returns ``None`` for spans over the cap."""
    sane_start = 1_700_000_000 * 1_000_000_000  # ~2023 UTC
    day_ns = 86400 * 1_000_000_000

    # Sub-epoch starts always rejected.
    assert _safe_duration_ns(0, 30 * 1_000_000_000) is None
    # Plausible recording: post-epoch, short span.
    assert _safe_duration_ns(sane_start, sane_start + 60 * 1_000_000_000) == 60 * 1_000_000_000
    # Multi-year span: bogus.
    assert _safe_duration_ns(sane_start, sane_start + 365 * day_ns) is None
    # Exactly at the cap is still accepted.
    assert (
        _safe_duration_ns(sane_start, sane_start + _MAX_PLAUSIBLE_DURATION_NS)
        == _MAX_PLAUSIBLE_DURATION_NS
    )
    # One nanosecond past the cap is rejected.
    assert _safe_duration_ns(sane_start, sane_start + _MAX_PLAUSIBLE_DURATION_NS + 1) is None
    # Constants are also exported, so callers can build their own SQL.
    assert SANE_EPOCH_NS > 0


def test_format_duration_ns_buckets() -> None:
    s = 1_000_000_000  # 1 second in ns
    assert _format_duration_ns(0, 30 * s) == "30.0s"
    assert _format_duration_ns(0, 125 * s) == "2m 5s"
    assert _format_duration_ns(0, (3600 + 600) * s) == "1h 10m"
    assert _format_duration_ns(0, (86400 + 7200) * s) == "1d 2h"
    assert _format_duration_ns(None, 1) == "-"
    assert _format_duration_ns(10, 10) == "-"


def _capture_stdout(call) -> tuple[int, str]:
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = call()
    return rc, buf.getvalue()


def _query_sort_fixture(tmp_path: Path) -> tuple[Path, dict[str, int]]:
    (tmp_path / "alpha.mcap").write_bytes(create_simple_mcap(num_messages=1))
    (tmp_path / "beta.mcap").write_bytes(create_simple_mcap(num_messages=2))
    db = tmp_path / "index.sqlite"
    assert scan_cmd(tmp_path, db=db) == 0

    raw = sqlite3.connect(db)
    try:
        rows = raw.execute("SELECT abs_path, content_id FROM current_file").fetchall()
    finally:
        raw.close()
    return db, {Path(path).name: int(content_id) for path, content_id in rows}


def _query_path_names(db: Path, *, sort_by: QuerySort | None = None) -> list[str]:
    if sort_by is None:
        rc, output = _capture_stdout(lambda: query_cmd(db=db, format="json"))
    else:
        rc, output = _capture_stdout(lambda: query_cmd(db=db, format="json", sort_by=sort_by))
    assert rc == 0
    return [Path(str(row["path"])).name for row in _json.loads(output)]


def test_format_compression_cell_variants() -> None:
    """Renderer copes with NULL, none, single-codec, and mixed-codec inputs."""
    # Pre-0005 row (or a rebuilt summary): nothing to say.
    assert "-" in _format_compression_cell(None, None, None)
    # Chunks exist but every one was stored uncompressed.
    assert "none" in _format_compression_cell("none", 100, 100)
    # Single codec, sensible ratio: 3 KB original -> 1 KB compressed.
    out = _format_compression_cell("zstd", 1000, 3000)
    assert "zstd" in out
    assert "3.00x" in out
    # Mixed codecs (some lz4, some zstd) round-trip both names and tag as mixed.
    mixed = _format_compression_cell("lz4,zstd", 500, 4000)
    assert "mixed" in mixed
    assert "lz4,zstd" in mixed
    # "none,zstd" is the canonical representation for a file with some
    # uncompressed chunks alongside compressed ones.
    none_zstd = _format_compression_cell("none,zstd", 200, 1000)
    assert "mixed" in none_zstd
    assert "none,zstd" in none_zstd


def test_info_shows_compression_for_compressed_mcap(tmp_path: Path) -> None:
    """Compression row appears in ``info`` after a fresh scan."""
    payload = BytesIO()
    writer = McapWriter(payload, compression=CompressionType.LZ4)
    writer.start()
    writer.add_schema(schema_id=1, name="x", encoding="ros2msg", data=b"")
    writer.add_channel(channel_id=1, topic="/t", message_encoding="cdr", schema_id=1)
    for i in range(64):
        writer.add_message(channel_id=1, log_time=i, publish_time=i, data=b"abc" * 128)
    writer.finish()
    (tmp_path / "rec.mcap").write_bytes(payload.getvalue())
    db = tmp_path / "index.sqlite"
    assert scan_cmd(tmp_path, db=db) == 0

    rc, output = _capture_stdout(lambda: info_cmd(str(tmp_path / "rec.mcap"), format="json", db=db))
    assert rc == 0
    identity = _json.loads(output)["identity"]
    assert identity["compression"] == "lz4"
    assert isinstance(identity["compressed_size_bytes"], int)
    assert isinstance(identity["uncompressed_size_bytes"], int)
    assert identity["uncompressed_size_bytes"] >= identity["compressed_size_bytes"]


def test_sessions_lists_scan_sessions(tmp_path: Path) -> None:
    """``sessions_cmd`` reports each scan with file / new / error counts."""
    (tmp_path / "rec.mcap").write_bytes(create_simple_mcap(num_messages=3))
    db = tmp_path / "index.sqlite"
    assert scan_cmd(tmp_path, db=db) == 0
    rc, output = _capture_stdout(lambda: sessions_cmd(db=db, format="json"))
    assert rc == 0
    rows = _json.loads(output)
    assert len(rows) == 1
    row = rows[0]
    assert row["root_path"] == str(tmp_path.resolve())
    assert row["observations"] == 1
    assert row["new_content"] == 1
    assert row["errors"] == 0
    assert isinstance(row["duration_ns"], int)
    assert row["duration_ns"] >= 0


def test_sessions_folder_filter_includes_scan_root_but_not_siblings(tmp_path: Path) -> None:
    db = tmp_path / "index.sqlite"
    for name in ("foo", "foobar"):
        folder = tmp_path / name
        folder.mkdir()
        (folder / "rec.mcap").write_bytes(create_simple_mcap(num_messages=1))
        assert scan_cmd(folder, db=db) == 0

    rc, output = _capture_stdout(lambda: sessions_cmd(tmp_path / "foo", db=db, format="json"))

    assert rc == 0
    roots = [row["root_path"] for row in _json.loads(output)]
    assert roots == [str((tmp_path / "foo").resolve())]


def test_errors_lists_scan_errors(tmp_path: Path) -> None:
    """A truly broken MCAP shows up in ``errors_cmd`` with ``kind=corrupt``."""
    (tmp_path / "good.mcap").write_bytes(create_simple_mcap(num_messages=2))
    (tmp_path / "broken.mcap").write_bytes(b"not an mcap file at all")
    db = tmp_path / "index.sqlite"
    assert scan_cmd(tmp_path, db=db) == 0

    rc, output = _capture_stdout(lambda: errors_cmd(db=db, format="json"))
    assert rc == 0
    rows = _json.loads(output)
    assert len(rows) == 1
    assert rows[0]["kind"] == "corrupt"
    assert rows[0]["path"].endswith("broken.mcap")

    # ``--kind`` filter eliminates non-matching kinds.
    rc, output = _capture_stdout(lambda: errors_cmd(db=db, format="json", kind="no_summary"))
    assert rc == 0
    assert _json.loads(output) == []

    # ``--format paths-only`` emits the file path on stdout.
    rc, output = _capture_stdout(lambda: errors_cmd(db=db, format="paths-only"))
    assert rc == 0
    assert output.strip().endswith("broken.mcap")


def test_timeline_buckets_by_day(tmp_path: Path) -> None:
    """``timeline_cmd`` buckets files by their recording start time."""
    # Two recordings on 2024-03-01 and one on 2024-03-02 (UTC).
    day_1_ns = 1_709_251_200 * 1_000_000_000  # 2024-03-01T00:00:00Z
    day_2_ns = 1_709_337_600 * 1_000_000_000  # 2024-03-02T00:00:00Z

    def _write(path: Path, log_time: int) -> None:
        out = BytesIO()
        w = McapWriter(out)
        w.start()
        w.add_schema(schema_id=1, name="pkg/msg/X", encoding="ros2msg", data=b"")
        w.add_channel(channel_id=1, topic="/t", message_encoding="cdr", schema_id=1)
        w.add_message(channel_id=1, log_time=log_time, publish_time=log_time, data=b"")
        w.finish()
        path.write_bytes(out.getvalue())

    _write(tmp_path / "a.mcap", day_1_ns)
    _write(tmp_path / "b.mcap", day_1_ns + 60_000_000_000)
    _write(tmp_path / "c.mcap", day_2_ns)

    db = tmp_path / "index.sqlite"
    assert scan_cmd(tmp_path, db=db) == 0

    rc, output = _capture_stdout(lambda: timeline_cmd(db=db, bucket="day"))
    assert rc == 0
    assert "2024-03-01" in output
    assert "2024-03-02" in output
    line_d1 = next(ln for ln in output.splitlines() if "2024-03-01" in ln)
    line_d2 = next(ln for ln in output.splitlines() if "2024-03-02" in ln)
    assert line_d1
    assert line_d2


def test_topics_lists_topics_with_counts(tmp_path: Path) -> None:
    (tmp_path / "rec.mcap").write_bytes(
        create_multi_topic_mcap(["/foo", "/bar"], messages_per_topic=4)
    )
    db = tmp_path / "index.sqlite"
    assert scan_cmd(tmp_path, db=db) == 0
    rc, output = _capture_stdout(lambda: topics_cmd(db=db, format="json"))
    assert rc == 0
    rows = _json.loads(output)
    by_topic = {r["topic"]: r for r in rows}
    assert set(by_topic) == {"/foo", "/bar"}
    assert by_topic["/foo"]["files"] == 1
    assert by_topic["/foo"]["messages"] == 4
    # Single-schema topic reports its schema name and a schemas count of 1.
    assert by_topic["/foo"]["schemas"] == 1
    assert isinstance(by_topic["/foo"]["schema"], str)


def test_topics_counts_distinct_schemas(tmp_path: Path) -> None:
    """A topic published with two different schemas reports schemas == 2."""

    def _file(schema_name: str, msg_log_time: int) -> bytes:
        out = BytesIO()
        w = McapWriter(out)
        w.start()
        w.add_schema(schema_id=1, name=schema_name, encoding="ros2msg", data=b"")
        w.add_channel(channel_id=1, topic="/x", message_encoding="cdr", schema_id=1)
        w.add_message(channel_id=1, log_time=msg_log_time, publish_time=msg_log_time, data=b"")
        w.finish()
        return out.getvalue()

    (tmp_path / "a.mcap").write_bytes(_file("pkg/msg/SchemaA", 1))
    (tmp_path / "b.mcap").write_bytes(_file("pkg/msg/SchemaB", 2))
    db = tmp_path / "index.sqlite"
    assert scan_cmd(tmp_path, db=db) == 0
    rc, output = _capture_stdout(lambda: topics_cmd(db=db, format="json"))
    assert rc == 0
    [row] = _json.loads(output)
    assert row["topic"] == "/x"
    assert row["files"] == 2
    assert row["schemas"] == 2
    assert row["schema"] in {"pkg/msg/SchemaA", "pkg/msg/SchemaB"}


def test_schemas_counts_topics_and_messages(tmp_path: Path) -> None:
    """One schema used by two topics + total message count surfaces."""
    out = BytesIO()
    w = McapWriter(out)
    w.start()
    w.add_schema(schema_id=1, name="pkg/msg/Shared", encoding="ros2msg", data=b"")
    w.add_channel(channel_id=1, topic="/a", message_encoding="cdr", schema_id=1)
    w.add_channel(channel_id=2, topic="/b", message_encoding="cdr", schema_id=1)
    for i in range(7):
        w.add_message(channel_id=1, log_time=i, publish_time=i, data=b"")
    for i in range(11):
        w.add_message(channel_id=2, log_time=i, publish_time=i, data=b"")
    w.finish()
    (tmp_path / "rec.mcap").write_bytes(out.getvalue())
    db = tmp_path / "index.sqlite"
    assert scan_cmd(tmp_path, db=db) == 0
    rc, output = _capture_stdout(lambda: schemas_cmd(db=db, format="json"))
    assert rc == 0
    [row] = _json.loads(output)
    assert row["name"] == "pkg/msg/Shared"
    assert row["files"] == 1
    assert row["topics"] == 2
    assert row["messages"] == 18


def test_topics_prefix_filter(tmp_path: Path) -> None:
    (tmp_path / "rec.mcap").write_bytes(
        create_multi_topic_mcap(["/foo/a", "/foo/b", "/bar"], messages_per_topic=2)
    )
    db = tmp_path / "index.sqlite"
    assert scan_cmd(tmp_path, db=db) == 0
    rc, output = _capture_stdout(lambda: topics_cmd("/foo", db=db, format="json"))
    assert rc == 0
    rows = _json.loads(output)
    assert {r["topic"] for r in rows} == {"/foo/a", "/foo/b"}


def test_topics_prefix_filter_treats_underscore_literally(tmp_path: Path) -> None:
    (tmp_path / "rec.mcap").write_bytes(
        create_multi_topic_mcap(["/foo_bar", "/fooXbar"], messages_per_topic=2)
    )
    db = tmp_path / "index.sqlite"
    assert scan_cmd(tmp_path, db=db) == 0

    rc, output = _capture_stdout(lambda: topics_cmd("/foo_bar", db=db, format="json"))

    assert rc == 0
    rows = _json.loads(output)
    assert [r["topic"] for r in rows] == ["/foo_bar"]


def test_topics_sort_by_name(tmp_path: Path) -> None:
    """``--sort-by name`` orders topics alphabetically ascending."""
    (tmp_path / "rec.mcap").write_bytes(
        create_multi_topic_mcap(["/zeta", "/alpha", "/mid"], messages_per_topic=1)
    )
    db = tmp_path / "index.sqlite"
    assert scan_cmd(tmp_path, db=db) == 0
    rc, output = _capture_stdout(lambda: topics_cmd(db=db, format="json", sort_by="name"))
    assert rc == 0
    rows = _json.loads(output)
    assert [r["topic"] for r in rows] == ["/alpha", "/mid", "/zeta"]


def test_topics_sort_by_messages(tmp_path: Path) -> None:
    """``--sort-by messages`` puts the chattiest topic first."""
    (tmp_path / "rec.mcap").write_bytes(
        # /many gets 20 messages, /few gets 3 — same shape via the helper.
        create_multi_topic_mcap(["/few"], messages_per_topic=3)
        # We need two topics with different counts; build manually instead:
    )
    payload = BytesIO()
    writer = McapWriter(payload)
    writer.start()
    writer.add_schema(schema_id=1, name="std/empty", encoding="ros2msg", data=b"")
    writer.add_channel(channel_id=1, topic="/few", message_encoding="cdr", schema_id=1)
    writer.add_channel(channel_id=2, topic="/many", message_encoding="cdr", schema_id=1)
    for i in range(3):
        writer.add_message(channel_id=1, log_time=i, publish_time=i, data=b"")
    for i in range(20):
        writer.add_message(channel_id=2, log_time=i, publish_time=i, data=b"")
    writer.finish()
    (tmp_path / "rec.mcap").write_bytes(payload.getvalue())
    db = tmp_path / "index.sqlite"
    assert scan_cmd(tmp_path, db=db) == 0
    rc, output = _capture_stdout(lambda: topics_cmd(db=db, format="json", sort_by="messages"))
    assert rc == 0
    rows = _json.loads(output)
    assert [r["topic"] for r in rows] == ["/many", "/few"]


def test_schemas_sort_by_name(tmp_path: Path) -> None:
    """``schemas --sort-by name`` orders schemas alphabetically ascending."""

    def _mcap_with_schema(schema_name: str, topic: str) -> bytes:
        output = BytesIO()
        writer = McapWriter(output)
        writer.start()
        writer.add_schema(
            schema_id=1, name=schema_name, encoding="ros2msg", data=schema_name.encode()
        )
        writer.add_channel(channel_id=1, topic=topic, message_encoding="cdr", schema_id=1)
        writer.add_message(channel_id=1, log_time=1, publish_time=1, data=b"")
        writer.finish()
        return output.getvalue()

    (tmp_path / "a.mcap").write_bytes(_mcap_with_schema("z/Latest", "/x"))
    (tmp_path / "b.mcap").write_bytes(_mcap_with_schema("a/Earliest", "/y"))
    db = tmp_path / "index.sqlite"
    assert scan_cmd(tmp_path, db=db) == 0
    rc, output = _capture_stdout(lambda: schemas_cmd(db=db, format="json", sort_by="name"))
    assert rc == 0
    rows = _json.loads(output)
    assert [r["name"] for r in rows] == ["a/Earliest", "z/Latest"]


def test_schemas_lists_schema_names(tmp_path: Path) -> None:
    (tmp_path / "rec.mcap").write_bytes(create_multi_topic_mcap(["/foo"], messages_per_topic=2))
    db = tmp_path / "index.sqlite"
    assert scan_cmd(tmp_path, db=db) == 0
    rc, output = _capture_stdout(lambda: schemas_cmd(db=db, format="json"))
    assert rc == 0
    rows = _json.loads(output)
    assert len(rows) == 1
    assert rows[0]["files"] == 1
    assert "name" in rows[0]


def test_schemas_prefix_filter_treats_underscore_literally(tmp_path: Path) -> None:
    def _mcap_with_schema(schema_name: str, topic: str) -> bytes:
        output = BytesIO()
        writer = McapWriter(output)
        writer.start()
        writer.add_schema(schema_id=1, name=schema_name, encoding="json", data=schema_name.encode())
        writer.add_channel(channel_id=1, topic=topic, message_encoding="json", schema_id=1)
        writer.add_message(channel_id=1, log_time=1, publish_time=1, data=b"{}")
        writer.finish()
        return output.getvalue()

    (tmp_path / "a.mcap").write_bytes(_mcap_with_schema("foo_bar", "/a"))
    (tmp_path / "b.mcap").write_bytes(_mcap_with_schema("fooXbar", "/b"))
    db = tmp_path / "index.sqlite"
    assert scan_cmd(tmp_path, db=db) == 0

    rc, output = _capture_stdout(lambda: schemas_cmd("foo_bar", db=db, format="json"))

    assert rc == 0
    rows = _json.loads(output)
    assert [r["name"] for r in rows] == ["foo_bar"]


def test_duplicates_groups_by_fingerprint(tmp_path: Path) -> None:
    payload = create_multi_topic_mcap(["/x"], messages_per_topic=3)
    (tmp_path / "a.mcap").write_bytes(payload)
    (tmp_path / "b.mcap").write_bytes(payload)
    (tmp_path / "unique.mcap").write_bytes(create_multi_topic_mcap(["/y"], messages_per_topic=2))
    db = tmp_path / "index.sqlite"
    assert scan_cmd(tmp_path, db=db) == 0

    rc, output = _capture_stdout(lambda: duplicates_cmd(db=db, format="json"))
    assert rc == 0
    rows = _json.loads(output)
    assert len(rows) == 1
    group = rows[0]
    assert group["copies"] == 2
    assert group["reclaimable_bytes"] == group["size_bytes"]
    assert {str((tmp_path / name).resolve()) for name in ("a.mcap", "b.mcap")} == set(
        group["paths"]
    )

    rc, paths_output = _capture_stdout(lambda: duplicates_cmd(db=db, format="paths-only"))
    assert rc == 0
    assert {str((tmp_path / name).resolve()) for name in ("a.mcap", "b.mcap")} == set(
        paths_output.strip().splitlines()
    )


def test_duplicates_do_not_group_same_summary_different_probe(tmp_path: Path) -> None:
    (tmp_path / "plain.mcap").write_bytes(
        create_simple_mcap(num_messages=3, compression=CompressionType.NONE)
    )
    (tmp_path / "zstd.mcap").write_bytes(
        create_simple_mcap(num_messages=3, compression=CompressionType.ZSTD)
    )
    db = tmp_path / "index.sqlite"
    assert scan_cmd(tmp_path, db=db) == 0

    rc, output = _capture_stdout(lambda: duplicates_cmd(db=db, format="json"))

    assert rc == 0
    assert _json.loads(output) == []


def test_info_by_path_shows_topics(tmp_path: Path) -> None:
    rec = tmp_path / "rec.mcap"
    rec.write_bytes(create_multi_topic_mcap(["/x", "/y"], messages_per_topic=2))
    db = tmp_path / "index.sqlite"
    assert scan_cmd(tmp_path, db=db) == 0

    rc, output = _capture_stdout(lambda: info_cmd(str(rec), db=db, format="json"))
    assert rc == 0
    payload = _json.loads(output)
    assert payload["identity"]["path"] == str(rec.resolve())
    assert payload["identity"]["message_count"] == 4
    topic_names = {entry["topic"] for entry in payload["topics"]}
    assert topic_names == {"/x", "/y"}


def test_info_table_reuses_channel_renderer(tmp_path: Path) -> None:
    rec = tmp_path / "rec.mcap"
    rec.write_bytes(create_multi_topic_mcap(["/x", "/y"], messages_per_topic=2))
    db = tmp_path / "index.sqlite"
    assert scan_cmd(tmp_path, db=db) == 0

    rc, output = _capture_stdout(lambda: info_cmd(str(rec), db=db, format="table"))

    assert rc == 0
    assert "Topics" in output
    assert "/x" in output
    assert "/y" in output
    topics_section = output.split("Topics (2)", 1)[1]
    assert "0 bytes" not in topics_section
    assert "N/A" in topics_section


def test_info_unknown_target_errors(tmp_path: Path) -> None:
    (tmp_path / "rec.mcap").write_bytes(create_multi_topic_mcap(["/x"], messages_per_topic=1))
    db = tmp_path / "index.sqlite"
    assert scan_cmd(tmp_path, db=db) == 0
    # Unknown fingerprint hex.
    assert info_cmd("deadbeefdeadbeefdeadbeefdeadbeef", db=db) == 1


def test_query_json_exposes_short_id_and_fingerprint(tmp_path: Path) -> None:
    """``query --format json`` carries enough identity to feed ``info``."""
    (tmp_path / "rec.mcap").write_bytes(create_multi_topic_mcap(["/x"], messages_per_topic=2))
    db = tmp_path / "index.sqlite"
    assert scan_cmd(tmp_path, db=db) == 0

    rc, output = _capture_stdout(lambda: query_cmd(db=db, format="json"))
    assert rc == 0
    rows = _json.loads(output)
    assert len(rows) == 1
    row = rows[0]
    assert row["summary_fingerprint"].startswith("s1:")
    assert len(row["summary_fingerprint"]) == 3 + 32
    assert row["short_id"] == row["summary_fingerprint"][3:11]


def test_query_defaults_to_newest_discovered(tmp_path: Path) -> None:
    db, content_ids = _query_sort_fixture(tmp_path)
    raw = sqlite3.connect(db)
    try:
        raw.execute(
            "UPDATE content SET first_seen_at_ns = 100 WHERE id = ?",
            (content_ids["alpha.mcap"],),
        )
        raw.execute(
            "UPDATE content SET first_seen_at_ns = 200 WHERE id = ?",
            (content_ids["beta.mcap"],),
        )
        raw.commit()
    finally:
        raw.close()

    assert _query_path_names(db) == ["beta.mcap", "alpha.mcap"]


def test_query_sort_by_path_is_still_available(tmp_path: Path) -> None:
    db, content_ids = _query_sort_fixture(tmp_path)
    raw = sqlite3.connect(db)
    try:
        raw.execute(
            "UPDATE content SET first_seen_at_ns = 200 WHERE id = ?",
            (content_ids["alpha.mcap"],),
        )
        raw.execute(
            "UPDATE content SET first_seen_at_ns = 100 WHERE id = ?",
            (content_ids["beta.mcap"],),
        )
        raw.commit()
    finally:
        raw.close()

    assert _query_path_names(db, sort_by="path") == ["alpha.mcap", "beta.mcap"]


def test_query_sort_by_observed_modified_and_end(tmp_path: Path) -> None:
    db, content_ids = _query_sort_fixture(tmp_path)
    raw = sqlite3.connect(db)
    try:
        raw.execute(
            "UPDATE file_observation SET observed_at_ns = 300 WHERE content_id = ?",
            (content_ids["alpha.mcap"],),
        )
        raw.execute(
            "UPDATE file_observation SET observed_at_ns = 100 WHERE content_id = ?",
            (content_ids["beta.mcap"],),
        )
        raw.execute(
            "UPDATE file_observation SET mtime_ns = 100 WHERE content_id = ?",
            (content_ids["alpha.mcap"],),
        )
        raw.execute(
            "UPDATE file_observation SET mtime_ns = 300 WHERE content_id = ?",
            (content_ids["beta.mcap"],),
        )
        raw.execute(
            "UPDATE content SET message_start_time_ns = ?, message_end_time_ns = ? WHERE id = ?",
            (SANE_EPOCH_NS, SANE_EPOCH_NS + 10, content_ids["alpha.mcap"]),
        )
        raw.execute(
            "UPDATE content SET message_start_time_ns = ?, message_end_time_ns = ? WHERE id = ?",
            (SANE_EPOCH_NS, SANE_EPOCH_NS + 20, content_ids["beta.mcap"]),
        )
        raw.commit()
    finally:
        raw.close()

    assert _query_path_names(db, sort_by="observed") == ["alpha.mcap", "beta.mcap"]
    assert _query_path_names(db, sort_by="modified") == ["beta.mcap", "alpha.mcap"]
    assert _query_path_names(db, sort_by="end") == ["beta.mcap", "alpha.mcap"]


def test_query_sort_by_short_alias(tmp_path: Path) -> None:
    db, content_ids = _query_sort_fixture(tmp_path)
    raw = sqlite3.connect(db)
    try:
        raw.execute(
            "UPDATE content SET first_seen_at_ns = 200 WHERE id = ?",
            (content_ids["alpha.mcap"],),
        )
        raw.execute(
            "UPDATE content SET first_seen_at_ns = 100 WHERE id = ?",
            (content_ids["beta.mcap"],),
        )
        raw.commit()
    finally:
        raw.close()

    buf = io.StringIO()
    with redirect_stdout(buf):
        try:
            index_app(["query", "-s", "path", "--format", "json", "--db", str(db)])
        except SystemExit as exc:
            rc = int(exc.code or 0)
        else:
            rc = 0
    output = buf.getvalue()

    assert rc == 0
    assert [Path(str(row["path"])).name for row in _json.loads(output)] == [
        "alpha.mcap",
        "beta.mcap",
    ]


def test_info_resolves_short_id(tmp_path: Path) -> None:
    """``info <short_id>`` resolves to the same content as the full fingerprint."""
    (tmp_path / "rec.mcap").write_bytes(create_multi_topic_mcap(["/x"], messages_per_topic=2))
    db = tmp_path / "index.sqlite"
    assert scan_cmd(tmp_path, db=db) == 0

    rc_query, query_out = _capture_stdout(lambda: query_cmd(db=db, format="json"))
    assert rc_query == 0
    short_id = _json.loads(query_out)[0]["short_id"]
    full_fp = _json.loads(query_out)[0]["summary_fingerprint"]

    for target in (short_id, short_id.upper(), f"s1:{short_id}", full_fp):
        rc, info_out = _capture_stdout(lambda t=target: info_cmd(t, db=db, format="json"))
        assert rc == 0, target
        payload = _json.loads(info_out)
        assert payload["identity"]["summary_fingerprint"] == full_fp
        assert payload["identity"]["short_id"] == short_id


def test_info_short_id_unknown_errors(tmp_path: Path) -> None:
    (tmp_path / "rec.mcap").write_bytes(create_multi_topic_mcap(["/x"], messages_per_topic=1))
    db = tmp_path / "index.sqlite"
    assert scan_cmd(tmp_path, db=db) == 0
    # 'deadbeef' is a valid 8-hex-char prefix but won't match anything indexed.
    assert info_cmd("deadbeef", db=db) == 1


def test_info_short_id_ambiguous_errors(tmp_path: Path) -> None:
    """A prefix that matches multiple content rows surfaces the candidates."""
    (tmp_path / "rec.mcap").write_bytes(create_multi_topic_mcap(["/x"], messages_per_topic=2))
    db = tmp_path / "index.sqlite"
    assert scan_cmd(tmp_path, db=db) == 0
    # Inject a second content row sharing a prefix with the indexed file's fp.
    # Use a raw connection so we bypass the FK chain for child tables (we just
    # need ``content`` rows for the prefix-resolver's LIKE query).
    raw = sqlite3.connect(db)
    try:
        real_fp = raw.execute("SELECT summary_fingerprint FROM content").fetchone()[0]
        prefix = real_fp[:11]  # 's1:' + 8 hex
        twin_fp = prefix + ("0" * (3 + 32 - len(prefix)))
        if twin_fp == real_fp:
            twin_fp = prefix + ("1" * (3 + 32 - len(prefix)))
        # Take the first session_id so the NOT NULL FK is satisfied.
        sid = raw.execute("SELECT id FROM scan_session LIMIT 1").fetchone()[0]
        raw.execute(
            "INSERT INTO content("
            "  summary_fingerprint, size_bytes, message_count, schema_count, "
            "  channel_count, attachment_count, metadata_count, chunk_count, "
            "  message_start_time_ns, message_end_time_ns, scan_kind, "
            "  first_seen_at_ns, first_seen_scan_session_id"
            ") VALUES (?, 0, 0, 0, 0, 0, 0, 0, 0, 0, 'test', 0, ?)",
            (twin_fp, sid),
        )
        raw.commit()
    finally:
        raw.close()

    assert info_cmd(prefix[3:], db=db) == 1


def test_query_time_range_overlap(tmp_path: Path) -> None:
    (tmp_path / "rec.mcap").write_bytes(create_multi_topic_mcap(["/x"], messages_per_topic=3))
    db = tmp_path / "index.sqlite"
    assert scan_cmd(tmp_path, db=db) == 0
    # The fixture's content has message_start_time/end_time near zero — any
    # window starting at 0 should overlap; one starting in the future should not.
    assert query_cmd(at="0", db=db, format="json") == 0
    rc, output = _capture_stdout(
        # Far-future window: ~year 2100 in ns, still within int64 range.
        lambda: query_cmd(since="4102444800000000000", db=db, format="json")
    )
    assert rc == 0
    assert _json.loads(output) == []


def test_status_with_underscore_folder_uses_literal_prefix(tmp_path: Path) -> None:
    """Folder filters match literal directory prefixes, excluding LIKE wildcards and siblings."""
    target = tmp_path / "foo_bar"
    prefixed = tmp_path / "foo_bar1"
    sibling = tmp_path / "fooXbar"
    target.mkdir()
    prefixed.mkdir()
    sibling.mkdir()
    (target / "rec.mcap").write_bytes(create_multi_topic_mcap(["/a"], messages_per_topic=3))
    (prefixed / "rec.mcap").write_bytes(create_multi_topic_mcap(["/c"], messages_per_topic=3))
    (sibling / "rec.mcap").write_bytes(create_multi_topic_mcap(["/b"], messages_per_topic=3))

    db = tmp_path / "index.sqlite"
    assert scan_cmd(tmp_path, db=db) == 0

    _where, params = _path_prefix_where(target)
    with open_db(db, read_only=True) as conn:
        rows = conn.execute(
            f"SELECT abs_path FROM current_file {_where}",  # noqa: S608
            params,
        ).fetchall()

    paths = {row[0] for row in rows}
    assert paths == {str((target / "rec.mcap").resolve())}
