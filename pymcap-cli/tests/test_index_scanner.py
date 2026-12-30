"""Integration tests for the sidecar index scanner."""

from __future__ import annotations

import struct
from concurrent.futures import ThreadPoolExecutor
from typing import IO, TYPE_CHECKING

import pytest
from pymcap_cli.index import scanner as index_scanner
from pymcap_cli.index.db import open_db
from pymcap_cli.index.scanner import scan, unpack_distribution_blob
from small_mcap import rebuild_summary

from tests.fixtures.mcap_generator import create_multi_topic_mcap, create_simple_mcap

if TYPE_CHECKING:
    import sqlite3
    from pathlib import Path

    from small_mcap import Summary


def _make_mcap_tree(root: Path, *, count: int = 3) -> list[Path]:
    paths: list[Path] = []
    for i in range(count):
        sub = root / f"sub{i}"
        sub.mkdir()
        p = sub / f"rec_{i}.mcap"
        p.write_bytes(create_simple_mcap(num_messages=10 + i))
        paths.append(p)
    return paths


def _count(conn: sqlite3.Connection, table: str) -> int:
    return conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]  # noqa: S608


def _truncate_after_data_section(path: Path) -> None:
    with path.open("r+b") as stream:
        info = rebuild_summary(
            stream,
            validate_crc=False,
            calculate_channel_sizes=False,
            exact_sizes=False,
        )
        stream.truncate(info.next_offset)


def test_walkers_match_and_finish_all_directories(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    files = _make_mcap_tree(tmp_path, count=10)
    (tmp_path / "ignored.txt").write_text("not an MCAP")
    parallel_progress: list[int] = []
    adaptive_progress: list[int] = []

    serial = list(index_scanner._iter_mcap_files(tmp_path, recurse=True, walker_workers=1))
    parallel = list(
        index_scanner._iter_mcap_files(
            tmp_path,
            recurse=True,
            walker_workers=4,
            on_dir_done=parallel_progress.append,
        )
    )
    monkeypatch.setattr(index_scanner, "_SLOW_DIRECTORY_SCAN_NS", 0)
    adaptive = list(
        index_scanner._iter_mcap_files(
            tmp_path,
            recurse=True,
            on_dir_done=adaptive_progress.append,
        )
    )

    assert {path for path, _ in serial} == set(files)
    assert {path for path, _ in parallel} == set(files)
    assert {path for path, _ in adaptive} == set(files)
    assert parallel_progress[-1] == 11
    assert adaptive_progress[-1] == 11


def test_adaptive_walker_does_not_time_consumer_work(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    child = tmp_path / "child"
    grandchild = child / "grandchild"
    grandchild.mkdir(parents=True)
    files = [
        tmp_path / "root.mcap",
        child / "child.mcap",
        grandchild / "grandchild.mcap",
    ]
    for path in files:
        path.write_bytes(b"")

    now_ns = 0
    monkeypatch.setattr(index_scanner.time, "perf_counter_ns", lambda: now_ns)

    def _fail_parallel(*_args, **_kwargs):
        pytest.fail("consumer time must not make the adaptive walker select threads")

    monkeypatch.setattr(index_scanner, "_iter_mcap_files_parallel", _fail_parallel)

    walker = index_scanner._iter_mcap_files(tmp_path, recurse=True)
    first = next(walker)
    now_ns = index_scanner._SLOW_DIRECTORY_SCAN_NS * 10
    discovered = [first, *walker]

    assert {path for path, _ in discovered} == set(files)


def test_force_rebuild_refreshes_existing_aggregates(tmp_path: Path) -> None:
    """``scan(force_rebuild=True)`` backfills derived columns on existing rows."""
    files = _make_mcap_tree(tmp_path, count=2)
    db = tmp_path / "index.sqlite"

    with open_db(db) as conn:
        scan(tmp_path, conn, pymcap_cli_version="test")
        assert _count(conn, "content") == 2
        # Simulate pre-0005 state: blow away the derived compression columns.
        conn.execute(
            "UPDATE content "
            "SET compression = NULL, "
            "    compressed_size_bytes = NULL, "
            "    uncompressed_size_bytes = NULL"
        )
        assert (
            conn.execute("SELECT COUNT(*) FROM content WHERE compression IS NULL").fetchone()[0]
            == 2
        )

    # ``--retry-errors`` alone would NOT touch these rows (no error to
    # retry), and a plain rescan would stat-skip both files. ``force_rebuild``
    # is the path that re-reads them.
    with open_db(db) as conn:
        scan(tmp_path, conn, pymcap_cli_version="test", force_rebuild=True)
        n_missing = conn.execute(
            "SELECT COUNT(*) FROM content WHERE compression IS NULL"
        ).fetchone()[0]
        assert n_missing == 0
        # Row count unchanged — ``force_rebuild`` updates, doesn't duplicate.
        assert _count(conn, "content") == 2
        # File count unchanged too.
        assert len(files) == 2


def test_first_scan_indexes_all(tmp_path: Path) -> None:
    files = _make_mcap_tree(tmp_path, count=3)
    db = tmp_path / "index.sqlite"

    with open_db(db) as conn:
        stats = scan(tmp_path, conn, pymcap_cli_version="test")
        assert stats.discovered == 3
        assert stats.indexed == 3
        assert stats.stat_skipped == 0
        assert stats.errored == 0

        assert _count(conn, "content") == 3
        assert _count(conn, "file_observation") == 3
        assert _count(conn, "content_channel") >= len(files)
        assert _count(conn, "content_schema") >= 1
        # ``content.chunk_count`` is populated from the MCAP Statistics
        # record. Per-chunk rows no longer live in their own table.
        chunk_totals = conn.execute(
            "SELECT MIN(chunk_count), SUM(chunk_count) FROM content"
        ).fetchone()
        assert chunk_totals[0] >= 1
        assert chunk_totals[1] >= 3


def test_rescan_skips_unchanged_via_stat(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _make_mcap_tree(tmp_path, count=2)
    db = tmp_path / "index.sqlite"

    with open_db(db) as conn:
        scan(tmp_path, conn, pymcap_cli_version="test")

    summary_calls = {"n": 0}
    original = index_scanner.read_info_approximate

    def _counting_read_info(*args, **kwargs):
        summary_calls["n"] += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(index_scanner, "read_info_approximate", _counting_read_info)

    def _fail_cache_load(*_args, **_kwargs):
        pytest.fail("unchanged scans should not load content fingerprint caches")

    monkeypatch.setattr(index_scanner, "_existing_file_to_summary", _fail_cache_load)
    monkeypatch.setattr(index_scanner, "_existing_summary_fingerprints", _fail_cache_load)

    with open_db(db) as conn:
        stats = scan(tmp_path, conn, pymcap_cli_version="test")
        assert stats.discovered == 2
        assert stats.stat_skipped == 2
        assert stats.indexed == 0
        assert stats.fingerprint_reused == 0
        assert summary_calls["n"] == 0


def test_load_summary_info_default_does_not_read_message_indexes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "rec.mcap"
    path.write_bytes(create_multi_topic_mcap(["/a", "/b"], messages_per_topic=5))

    def _fail_read_info_approximate(*_args, **_kwargs):
        pytest.fail("read_info_approximate should be opt-in for index scans")

    monkeypatch.setattr(index_scanner, "read_info_approximate", _fail_read_info_approximate)

    with path.open("rb") as stream:
        info, scan_kind = index_scanner._load_summary_info(
            stream,
            rebuild_missing=False,
            read_message_indexes=False,
        )

    assert scan_kind == "summary"
    assert info.summary.statistics is not None
    assert info.channel_sizes is None
    assert info.chunk_information is None


def test_moved_file_reuses_fingerprint(tmp_path: Path) -> None:
    p = tmp_path / "orig.mcap"
    p.write_bytes(create_simple_mcap(num_messages=5))
    db = tmp_path / "index.sqlite"

    with open_db(db) as conn:
        scan(tmp_path, conn, pymcap_cli_version="test")
        assert _count(conn, "content") == 1

    moved = tmp_path / "moved.mcap"
    p.rename(moved)

    with open_db(db) as conn:
        stats = scan(tmp_path, conn, pymcap_cli_version="test")
        assert stats.deleted == 1
        assert stats.fingerprint_reused == 1
        assert stats.indexed == 0
        assert _count(conn, "content") == 1  # still one content row
        # Three observations: original + tombstone + alias.
        assert _count(conn, "file_observation") == 3
        current_paths = {
            row[0] for row in conn.execute("SELECT abs_path FROM current_file").fetchall()
        }
        assert current_paths == {str(moved.resolve())}


def test_deleted_file_is_removed_from_current_file(tmp_path: Path) -> None:
    p = tmp_path / "rec.mcap"
    p.write_bytes(create_simple_mcap(num_messages=5))
    db = tmp_path / "index.sqlite"

    with open_db(db) as conn:
        scan(tmp_path, conn, pymcap_cli_version="test")

    p.unlink()

    with open_db(db) as conn:
        stats = scan(tmp_path, conn, pymcap_cli_version="test")
        assert stats.deleted == 1
        current = conn.execute(
            "SELECT abs_path FROM current_file WHERE abs_path=?",
            (str(p.resolve()),),
        ).fetchone()
        assert current is None
        current_counts = conn.execute(
            "SELECT content_id, file_count FROM content_current_file_count"
        ).fetchall()
        assert current_counts == []
        tombstone = conn.execute(
            "SELECT obs.is_deleted FROM file_observation obs "
            "JOIN file_path fp ON fp.id = obs.file_path_id "
            "WHERE fp.value = ? ORDER BY obs.id DESC LIMIT 1",
            (str(p.resolve()),),
        ).fetchone()
        assert tombstone == (1,)


def test_duplicate_file_in_same_scan_reuses_single_content_row(tmp_path: Path) -> None:
    payload = create_simple_mcap(num_messages=5)
    (tmp_path / "a.mcap").write_bytes(payload)
    (tmp_path / "b.mcap").write_bytes(payload)
    db = tmp_path / "index.sqlite"

    with open_db(db) as conn:
        stats = scan(tmp_path, conn, pymcap_cli_version="test")
        assert stats.indexed == 1
        assert stats.fingerprint_reused == 1
        assert _count(conn, "content") == 1
        assert _count(conn, "file_observation") == 2
        current_counts = conn.execute(
            "SELECT file_count FROM content_current_file_count"
        ).fetchall()
        assert current_counts == [(2,)]


def test_corrupt_file_records_scan_error(tmp_path: Path) -> None:
    bad = tmp_path / "bad.mcap"
    bad.write_bytes(b"not a real mcap" * 100)
    db = tmp_path / "index.sqlite"

    with open_db(db) as conn:
        stats = scan(tmp_path, conn, pymcap_cli_version="test")
        assert stats.errored == 1
        assert stats.indexed == 0
        assert stats.errored_by_kind == {"corrupt": 1}
        errs = conn.execute(
            "SELECT fp.value, se.error_kind FROM scan_error se "
            "JOIN file_path fp ON fp.id = se.file_path_id"
        ).fetchall()
        assert len(errs) == 1
        assert errs[0][0] == str(bad.resolve())
        current = conn.execute(
            "SELECT abs_path, summary_fingerprint FROM current_file WHERE abs_path=?",
            (str(bad.resolve()),),
        ).fetchone()
        assert current == (str(bad.resolve()), None)
        assert _count(conn, "content_current_file_count") == 0


def test_error_file_skipped_on_rescan(tmp_path: Path) -> None:
    bad = tmp_path / "bad.mcap"
    bad.write_bytes(b"not a real mcap" * 100)
    db = tmp_path / "index.sqlite"

    with open_db(db) as conn:
        scan(tmp_path, conn, pymcap_cli_version="test")

    with open_db(db) as conn:
        stats = scan(tmp_path, conn, pymcap_cli_version="test")
        assert stats.error_skipped == 1
        assert stats.errored == 0


def test_summaryless_file_is_not_rebuilt_by_default(tmp_path: Path) -> None:
    path = tmp_path / "summaryless.mcap"
    path.write_bytes(create_simple_mcap(num_messages=5))
    _truncate_after_data_section(path)
    db = tmp_path / "index.sqlite"

    with open_db(db) as conn:
        stats = scan(tmp_path, conn, pymcap_cli_version="test")
        assert stats.discovered == 1
        assert stats.indexed == 0
        assert stats.errored == 1
        assert stats.errored_by_kind == {"no_summary": 1}
        assert _count(conn, "content") == 0
        current = conn.execute(
            "SELECT summary_fingerprint FROM current_file WHERE abs_path=?",
            (str(path.resolve()),),
        ).fetchone()
        assert current == (None,)


def test_summaryless_file_rebuild_requires_opt_in(tmp_path: Path) -> None:
    path = tmp_path / "summaryless.mcap"
    path.write_bytes(create_simple_mcap(num_messages=5))
    _truncate_after_data_section(path)
    db = tmp_path / "index.sqlite"

    with open_db(db) as conn:
        scan(tmp_path, conn, pymcap_cli_version="test")

    with open_db(db) as conn:
        stats = scan(tmp_path, conn, pymcap_cli_version="test", rebuild_missing=True)
        assert stats.indexed == 1
        assert stats.error_skipped == 0
        assert stats.errored == 0
        scan_kind = conn.execute("SELECT scan_kind FROM content").fetchone()[0]
        assert scan_kind == "rebuilt"
        channel_metrics = conn.execute(
            "SELECT uncompressed_size_bytes, message_start_time_ns, "
            "       message_end_time_ns, distribution_blob "
            "FROM content_channel"
        ).fetchall()
        assert channel_metrics
        for size_bytes, start_ns, end_ns, distribution_blob in channel_metrics:
            assert isinstance(size_bytes, int)
            assert isinstance(start_ns, int)
            assert isinstance(end_ns, int)
            assert distribution_blob is not None


def test_corrupt_rescan_clears_current_fingerprint(tmp_path: Path) -> None:
    path = tmp_path / "rec.mcap"
    path.write_bytes(create_simple_mcap(num_messages=5))
    db = tmp_path / "index.sqlite"

    with open_db(db) as conn:
        scan(tmp_path, conn, pymcap_cli_version="test")

    path.write_bytes(b"not a real mcap" * 100)

    with open_db(db) as conn:
        stats = scan(tmp_path, conn, pymcap_cli_version="test")
        assert stats.errored == 1
        current = conn.execute(
            "SELECT summary_fingerprint FROM current_file WHERE abs_path=?",
            (str(path.resolve()),),
        ).fetchone()
        assert current == (None,)


def test_multi_topic_records_channels_and_chunks(tmp_path: Path) -> None:
    p = tmp_path / "multi.mcap"
    p.write_bytes(create_multi_topic_mcap(["/a", "/b", "/c"], messages_per_topic=5))
    db = tmp_path / "index.sqlite"

    with open_db(db) as conn:
        scan(tmp_path, conn, pymcap_cli_version="test")
        topics = {row[0] for row in conn.execute("SELECT name FROM topic").fetchall()}
        assert topics == {"/a", "/b", "/c"}
        # ``chunk_count`` from the MCAP Statistics record lives on ``content``.
        assert conn.execute("SELECT MAX(chunk_count) FROM content").fetchone()[0] >= 1
        schemas = conn.execute("SELECT name FROM schema").fetchall()
        assert len(schemas) == 1


def test_default_scan_leaves_message_index_metrics_unknown(tmp_path: Path) -> None:
    p = tmp_path / "multi.mcap"
    p.write_bytes(create_multi_topic_mcap(["/a", "/b"], messages_per_topic=20))
    db = tmp_path / "index.sqlite"

    with open_db(db) as conn:
        scan(tmp_path, conn, pymcap_cli_version="test")
        rows = conn.execute(
            "SELECT uncompressed_size_bytes, message_start_time_ns, "
            "       message_end_time_ns, distribution_blob "
            "FROM content_channel"
        ).fetchall()
        assert rows
        assert all(row == (None, None, None, None) for row in rows)


def test_per_channel_stats_populated(tmp_path: Path) -> None:
    """``content_channel`` carries per-channel size and time range after v6."""
    p = tmp_path / "multi.mcap"
    p.write_bytes(create_multi_topic_mcap(["/a", "/b"], messages_per_topic=20))
    db = tmp_path / "index.sqlite"

    with open_db(db) as conn:
        scan(tmp_path, conn, pymcap_cli_version="test", read_message_indexes=True)
        rows = conn.execute(
            "SELECT t.name, cc.message_count, cc.uncompressed_size_bytes, "
            "       cc.message_start_time_ns, cc.message_end_time_ns "
            "FROM content_channel cc "
            "JOIN channel_signature sig ON sig.id = cc.channel_signature_id "
            "JOIN topic t ON t.id = sig.topic_id "
            "ORDER BY t.name"
        ).fetchall()
        assert len(rows) == 2
        for topic, msg_count, size_bytes, start_ns, end_ns in rows:
            assert msg_count == 20, topic
            # ``read_info_approximate`` populates approximate uncompressed sizes
            # from MessageIndex offset deltas. Just assert it's a positive int.
            assert isinstance(size_bytes, int), topic
            assert size_bytes > 0, topic
            assert isinstance(start_ns, int), topic
            assert isinstance(end_ns, int), topic
            assert end_ns >= start_ns, topic


def test_per_channel_distribution_blob_round_trip(tmp_path: Path) -> None:
    """``distribution_blob`` packs the shared info histogram and unpacks back."""
    p = tmp_path / "rec.mcap"
    p.write_bytes(create_multi_topic_mcap(["/foo"], messages_per_topic=64))
    db = tmp_path / "index.sqlite"
    with open_db(db) as conn:
        scan(tmp_path, conn, pymcap_cli_version="test", read_message_indexes=True)
        blob, msg_count = conn.execute(
            "SELECT cc.distribution_blob, cc.message_count "
            "FROM content_channel cc "
            "JOIN channel_signature sig ON sig.id = cc.channel_signature_id "
            "JOIN topic t ON t.id = sig.topic_id WHERE t.name = '/foo'"
        ).fetchone()
    assert blob is not None
    bins = unpack_distribution_blob(blob)
    assert bins is not None
    assert 20 <= len(bins) <= 80
    assert sum(bins) == msg_count


def test_force_rebuild_backfills_per_channel_stats(tmp_path: Path) -> None:
    """Existing rows with NULL per-channel stats get repopulated on --force-rebuild."""
    p = tmp_path / "rec.mcap"
    p.write_bytes(create_multi_topic_mcap(["/x", "/y"], messages_per_topic=15))
    db = tmp_path / "index.sqlite"

    with open_db(db) as conn:
        scan(tmp_path, conn, pymcap_cli_version="test", read_message_indexes=True)
        # Simulate a pre-v6 row by nulling the new columns.
        conn.execute(
            "UPDATE content_channel SET uncompressed_size_bytes = NULL, "
            "message_start_time_ns = NULL, message_end_time_ns = NULL, "
            "distribution_blob = NULL"
        )
        null_before = conn.execute(
            "SELECT COUNT(*) FROM content_channel "
            "WHERE uncompressed_size_bytes IS NULL OR distribution_blob IS NULL"
        ).fetchone()[0]
        assert null_before == 2

    with open_db(db) as conn:
        scan(
            tmp_path,
            conn,
            pymcap_cli_version="test",
            force_rebuild=True,
            read_message_indexes=True,
        )
        null_after = conn.execute(
            "SELECT COUNT(*) FROM content_channel "
            "WHERE uncompressed_size_bytes IS NULL OR distribution_blob IS NULL"
        ).fetchone()[0]
        assert null_after == 0


def test_force_rebuild_summary_only_preserves_channel_metrics(tmp_path: Path) -> None:
    p = tmp_path / "rec.mcap"
    p.write_bytes(create_multi_topic_mcap(["/x", "/y"], messages_per_topic=15))
    db = tmp_path / "index.sqlite"

    with open_db(db) as conn:
        scan(tmp_path, conn, pymcap_cli_version="test", read_message_indexes=True)
        before = conn.execute(
            "SELECT mcap_channel_id, uncompressed_size_bytes, message_start_time_ns, "
            "       message_end_time_ns, distribution_blob "
            "FROM content_channel ORDER BY mcap_channel_id"
        ).fetchall()
        assert before
        assert all(row[1] is not None and row[4] is not None for row in before)

    with open_db(db) as conn:
        scan(tmp_path, conn, pymcap_cli_version="test", force_rebuild=True)
        after = conn.execute(
            "SELECT mcap_channel_id, uncompressed_size_bytes, message_start_time_ns, "
            "       message_end_time_ns, distribution_blob "
            "FROM content_channel ORDER BY mcap_channel_id"
        ).fetchall()
        assert after == before


def test_identical_schemas_are_deduplicated_across_content(tmp_path: Path) -> None:
    """Two distinct MCAPs (different fingerprints) that share schema bytes
    must collapse to one row in the global `schema` table."""
    a = tmp_path / "a.mcap"
    b = tmp_path / "b.mcap"
    a.write_bytes(create_simple_mcap(num_messages=3))
    b.write_bytes(create_simple_mcap(num_messages=7))
    db = tmp_path / "index.sqlite"

    with open_db(db) as conn:
        scan(tmp_path, conn, pymcap_cli_version="test")
        # Two distinct content rows, but only one shared schema.
        assert _count(conn, "content") == 2
        assert _count(conn, "schema") == 1
        # content_schema has one mapping per (content_id, schema_id).
        rows = conn.execute("SELECT cs.content_id, cs.schema_id FROM content_schema cs").fetchall()
        assert len(rows) == 2
        assert len({pk for _cid, pk in rows}) == 1


def test_byte_cache_rescan_skips_rebuild(tmp_path: Path, monkeypatch) -> None:
    """A byte-identical file under a new path must be aliased via file_fingerprint,
    not re-summarised."""
    payload = create_simple_mcap(num_messages=4)
    (tmp_path / "orig.mcap").write_bytes(payload)
    db = tmp_path / "index.sqlite"

    with open_db(db) as conn:
        scan(tmp_path, conn, pymcap_cli_version="test")

    # Now copy the same bytes to a new location and ensure the rebuild path
    # never runs on the second scan.
    moved = tmp_path / "copy.mcap"
    moved.write_bytes(payload)

    rebuild_calls = {"n": 0}
    original_load = index_scanner._load_summary_info

    def _counting_load(*args, **kwargs):
        rebuild_calls["n"] += 1
        return original_load(*args, **kwargs)

    monkeypatch.setattr(index_scanner, "_load_summary_info", _counting_load)

    def _fail_process_pool(*_args, **_kwargs):
        pytest.fail("small incremental scans should stay in process")

    monkeypatch.setattr(index_scanner, "ProcessPoolExecutor", _fail_process_pool)

    with open_db(db) as conn:
        stats = scan(tmp_path, conn, pymcap_cli_version="test")
        # First file's stat hits the stat-skip path; the new copy goes through
        # the byte cache and aliases without re-loading the summary.
        assert stats.stat_skipped == 1
        assert stats.fingerprint_reused == 1
        assert rebuild_calls["n"] == 0
        # Still only one content row — the new file aliases the existing one.
        assert _count(conn, "content") == 1


def test_retry_errors_rescans_failed_file(tmp_path: Path) -> None:
    bad = tmp_path / "bad.mcap"
    bad.write_bytes(b"not a real mcap" * 100)
    db = tmp_path / "index.sqlite"

    with open_db(db) as conn:
        scan(tmp_path, conn, pymcap_cli_version="test")

    with open_db(db) as conn:
        stats = scan(tmp_path, conn, pymcap_cli_version="test")
        assert stats.error_skipped == 1
        assert stats.errored == 0

    with open_db(db) as conn:
        stats = scan(tmp_path, conn, pymcap_cli_version="test", retry_errors=True)
        assert stats.error_skipped == 0
        assert stats.errored == 1
        assert _count(conn, "scan_error") == 2


def test_scan_with_parallel_jobs(tmp_path: Path) -> None:
    _make_mcap_tree(tmp_path, count=8)
    db = tmp_path / "index.sqlite"

    with open_db(db) as conn:
        stats = scan(tmp_path, conn, pymcap_cli_version="test", jobs=4)
        assert stats.discovered == 8
        assert stats.indexed == 8
        assert stats.errored == 0
        assert _count(conn, "content") == 8
        assert _count(conn, "file_observation") == 8


def test_session_finished_on_exception(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _make_mcap_tree(tmp_path, count=2)
    db = tmp_path / "index.sqlite"

    original = index_scanner._record_observation
    calls = {"n": 0}

    def _explode(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("boom")
        return original(*args, **kwargs)

    monkeypatch.setattr(index_scanner, "_record_observation", _explode)

    with open_db(db) as conn:
        with pytest.raises(RuntimeError, match="boom"):
            scan(tmp_path, conn, pymcap_cli_version="test")

        row = conn.execute(
            "SELECT finished_at_ns FROM scan_session ORDER BY id DESC LIMIT 1"
        ).fetchone()
        assert row is not None
        assert row[0] is not None


def test_scan_records_a_damaged_summary_and_continues(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    damaged, _ = sorted(_make_mcap_tree(tmp_path, count=2))
    get_summary = index_scanner.get_summary

    def read_damaged(stream: IO[bytes]) -> Summary | None:
        if stream.name == str(damaged):
            raise struct.error("unpack requires a buffer of 8 bytes")
        return get_summary(stream)

    monkeypatch.setattr(index_scanner, "get_summary", read_damaged)
    with open_db(tmp_path / "index.sqlite") as conn:
        stats = scan(tmp_path, conn, pymcap_cli_version="test", jobs=1)
        [message] = conn.execute("SELECT error_message FROM scan_error").fetchone()

    assert (stats.indexed, stats.errored_by_kind) == (1, {"corrupt": 1})
    assert message == "error: unpack requires a buffer of 8 bytes"


def test_scan_while_another_process_writes_waits_for_it(tmp_path: Path) -> None:
    root = tmp_path / "recordings"
    root.mkdir()
    _make_mcap_tree(root, count=300)
    db_path = tmp_path / "index.sqlite"
    with open_db(db_path):
        pass

    def scan_root(jobs: int) -> int:
        with open_db(db_path) as conn:
            return scan(root, conn, pymcap_cli_version="test", jobs=jobs).errored

    with ThreadPoolExecutor(3) as executor:
        assert list(executor.map(scan_root, [1, 1, 1])) == [0, 0, 0]
    with open_db(db_path) as conn:
        counts = conn.execute("SELECT file_count FROM content_current_file_count").fetchall()
    assert sum(count for (count,) in counts) == 300


def test_scan_accepts_an_inode_that_sqlite_cannot_store(tmp_path: Path) -> None:
    [recording] = _make_mcap_tree(tmp_path, count=1)
    inp = index_scanner._ScanInput(recording, size_bytes=1, mtime_ns=1, inode=2**64 - 1)
    with open_db(tmp_path / "index.sqlite") as conn:
        session_id = index_scanner.start_session(conn, tmp_path, "test")
        index_scanner._record_observation(conn, inp, "0a", None, session_id)

        assert conn.execute("SELECT inode FROM current_file").fetchone() == (None,)


def test_scan_as_rescan_leaves_a_session_only_for_changes(tmp_path: Path) -> None:
    _make_mcap_tree(tmp_path, count=1)
    with open_db(tmp_path / "index.sqlite") as conn:
        for _ in range(3):
            scan(tmp_path, conn, pymcap_cli_version="test", is_rescan=True)

        assert _count(conn, "scan_session") == 1


def test_scan_leaves_recently_changed_files_for_later(tmp_path: Path) -> None:
    recording = tmp_path / "example.mcap"
    recording.write_bytes(create_simple_mcap())
    with open_db(tmp_path / "index.sqlite") as conn:
        assert scan(tmp_path, conn, pymcap_cli_version="test", settle_s=60).indexed == 0
        assert scan(tmp_path, conn, pymcap_cli_version="test").indexed == 1

        recording.write_bytes(create_simple_mcap(num_messages=3))
        stats = scan(tmp_path, conn, pymcap_cli_version="test", settle_s=60)

        assert (stats.indexed, stats.deleted) == (0, 0)
        assert _count(conn, "current_file") == 1
