"""Tests for the state of data derived from recordings."""

from __future__ import annotations

from typing import TYPE_CHECKING

from pymcap_cli.index.db import open_db
from pymcap_cli.index.derived import (
    load_derived_fields,
    load_summaries,
    lookup_files,
    record_derived,
)
from pymcap_cli.index.scanner import scan
from small_mcap import McapWriter

if TYPE_CHECKING:
    from pathlib import Path


def _write(path: Path, times_ns: list[int]) -> None:
    with path.open("wb") as stream:
        writer = McapWriter(stream, chunk_size=1)
        writer.start()
        writer.add_schema(1, "example/A", "text", b"a")
        writer.add_schema(2, "example/B", "text", b"b")
        writer.add_channel(1, "/mixed", "raw", 1)
        writer.add_channel(2, "/mixed", "raw", 2)
        writer.add_channel(3, "/CAM_FRONT", "raw", 0)
        for time_ns in times_ns:
            for channel_id in (1, 2):
                writer.add_message(channel_id, time_ns, b"payload", publish_time=time_ns)
        writer.finish()


def test_lookup_files_returns_the_state_of_one_kind(tmp_path: Path) -> None:
    recording = tmp_path / "example.mcap"
    unreadable = tmp_path / "unreadable.mcap"
    _write(recording, [1_700_000_000_000_000_000])
    unreadable.write_bytes(b"not an MCAP")
    paths = [str(recording), str(unreadable), str(tmp_path / "missing.mcap")]
    with open_db(tmp_path / "index.sqlite") as conn:
        scan(tmp_path, conn, pymcap_cli_version="test", jobs=1)
        files = lookup_files(conn, paths, "previews")
        assert files.keys() == {str(recording), str(unreadable)}
        assert files[str(unreadable)].content is None
        content = files[str(recording)].content
        assert content is not None
        fingerprint = files[str(recording)].fingerprint
        assert content.start_time_ns == 1_700_000_000_000_000_000
        assert files[str(recording)].derived is None

        record_derived(conn, fingerprint, "previews", 3, ValueError("no chunks"))
        failed = lookup_files(conn, paths, "previews")[str(recording)].derived
        assert failed is not None
        assert (failed.version, failed.has_error) == (3, True)
        assert load_derived_fields(conn, [fingerprint], "previews") == {}

        record_derived(conn, fingerprint, "previews", 4, {"thumbnail": "0.jpg"})
        made = lookup_files(conn, paths, "previews")[str(recording)].derived
        assert made is not None
        assert (made.version, made.has_error) == (4, False)
        assert load_derived_fields(conn, [fingerprint], "previews") == {
            fingerprint: {"thumbnail": "0.jpg"}
        }
        assert lookup_files(conn, paths, "other")[str(recording)].derived is None


def test_load_summaries_merges_channels_and_leaves_out_unset_clocks(tmp_path: Path) -> None:
    _write(tmp_path / "example.mcap", [5, 1_700_000_000_000_000_000, 1_700_000_002_000_000_000])
    with open_db(tmp_path / "index.sqlite") as conn:
        scan(tmp_path, conn, pymcap_cli_version="test", jobs=1)
        [summary] = load_summaries(conn, [1]).values()

    assert summary.topics == [
        {"name": "/CAM_FRONT", "schema": ""},
        {"name": "/mixed", "schema": "(multiple)", "messages": 6},
    ]
    assert summary.message_count == 6
    assert summary.start_time_ns == 1_700_000_000_000_000_000
    assert summary.end_time_ns == 1_700_000_002_000_000_000
