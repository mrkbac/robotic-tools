"""End-to-end tests for the pluggable Exporter pipeline.

Exercises each format exporter against the prebuilt
``tests/fixtures/image_compressed.mcap`` plus a synthetic ROS2 fixture for
non-image formats.
"""

from __future__ import annotations

import io
import json
import struct
from csv import DictReader
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, ClassVar

import pytest
from pymcap_cli.cmd.export_csv_cmd import export_csv
from pymcap_cli.constants import NS_TO_SEC
from pymcap_cli.core.message_filter import MessageFilterOptions
from pymcap_cli.exporters import run_export
from pymcap_cli.exporters.csv_exporter import CsvExporter
from pymcap_cli.exporters.derived_columns import ColumnSelection
from pymcap_cli.exporters.image_exporter import (
    ImageExporter,
    _format_to_extension,
    _raw_image_to_pil,
    _resolve_raw_encoder,
    _supported_image_formats,
)
from pymcap_cli.exporters.json_exporter import JsonExporter
from pymcap_cli.exporters.structured import StructuredExporter, StructuredRecord
from small_mcap import CompressionType, McapWriter

if TYPE_CHECKING:
    from pymcap_cli.exporters.base import TopicContext, Writer

FIXTURE_DIR = Path(__file__).parent / "fixtures"


class _MemoryWriter:
    def __init__(self) -> None:
        self.records: list[StructuredRecord] = []
        self.is_closed = False

    def write(self, record: StructuredRecord) -> None:
        self.records.append(record)

    def close(self) -> None:
        self.is_closed = True


class _MemoryExporter(StructuredExporter):
    name: ClassVar[str] = "memory"

    def __init__(self, *, select: list[str] | None = None) -> None:
        super().__init__(select=select)
        self.writer = _MemoryWriter()

    def create_writer(self, _ctx: TopicContext) -> Writer[StructuredRecord]:
        return self.writer


def _make_pose_mcap(
    path: Path,
    *,
    num_messages: int = 5,
    log_time_ns: int | None = None,
) -> None:
    """Write a tiny ROS2 MCAP with a single ``/pose`` topic.

    Uses the ROS2 ``Pose`` schema with a ``cdr`` payload so the standard
    ``mcap_ros2_support_fast`` decoder picks it up.
    """
    schema = b"""# Geometry-style Pose
float64 x
float64 y
float64 z
"""

    buf = io.BytesIO()
    writer = McapWriter(buf, chunk_size=64 * 1024, compression=CompressionType.NONE)
    writer.start(profile="ros2", library="pymcap-cli-tests")
    writer.add_schema(schema_id=1, name="test_msgs/Pose", encoding="ros2msg", data=schema)
    writer.add_channel(channel_id=1, topic="/pose", message_encoding="cdr", schema_id=1)
    # CDR encapsulation header (4 bytes: little-endian, no options) + 3 x float64.
    cdr_header = b"\x00\x01\x00\x00"
    for i in range(num_messages):
        timestamp = i * NS_TO_SEC if log_time_ns is None else log_time_ns
        payload = cdr_header + struct.pack("<ddd", float(i), float(i + 1), float(i + 2))
        writer.add_message(
            channel_id=1,
            log_time=timestamp,
            publish_time=timestamp,
            data=payload,
        )
    writer.finish()
    path.write_bytes(buf.getvalue())


def _make_same_topic_pose_mcap(path: Path) -> None:
    """Write two channels with the same topic so exporter dispatch is channel-safe."""
    schema = b"""# Geometry-style Pose
float64 x
float64 y
float64 z
"""

    buf = io.BytesIO()
    writer = McapWriter(buf, chunk_size=64 * 1024, compression=CompressionType.NONE)
    writer.start(profile="ros2", library="pymcap-cli-tests")
    writer.add_schema(schema_id=1, name="test_msgs/Pose", encoding="ros2msg", data=schema)
    writer.add_channel(channel_id=1, topic="/pose", message_encoding="cdr", schema_id=1)
    writer.add_channel(channel_id=2, topic="/pose", message_encoding="cdr", schema_id=1)

    cdr_header = b"\x00\x01\x00\x00"
    for channel_id, x in ((1, 1.0), (2, 2.0)):
        payload = cdr_header + struct.pack("<ddd", x, x + 1.0, x + 2.0)
        writer.add_message(
            channel_id=channel_id,
            log_time=channel_id,
            publish_time=channel_id,
            data=payload,
        )
    writer.finish()
    path.write_bytes(buf.getvalue())


def test_csv_exporter_writes_one_file_per_topic(tmp_path):
    src = tmp_path / "src.mcap"
    _make_pose_mcap(src, num_messages=3)

    out = tmp_path / "out"
    rc = run_export(file=str(src), output=out, exporter=CsvExporter())
    assert rc == 0

    csvs = list(out.glob("*.csv"))
    assert len(csvs) == 1
    text = csvs[0].read_text()
    lines = text.strip().splitlines()
    assert len(lines) == 4  # header + 3 rows
    assert "x" in lines[0]
    assert "y" in lines[0]
    assert "z" in lines[0]
    assert "_log_time_ns" in lines[0]


def test_column_selection_rejects_stream_modifiers():
    with pytest.raises(ValueError, match="stream modifiers"):
        ColumnSelection(["dx=/pose.x.@@delta"])


def test_structured_exporter_owns_projection_and_message_dispatch(tmp_path):
    src = tmp_path / "src.mcap"
    _make_pose_mcap(src, num_messages=2)
    exporter = _MemoryExporter(select=["magnitude=/pose.@norm"])

    rc = run_export(
        file=str(src),
        output=tmp_path / "out",
        exporter=exporter,
    )

    assert rc == 0
    assert exporter.writer.is_closed
    assert [record.log_time_ns for record in exporter.writer.records] == [0, NS_TO_SEC]
    assert [record.columns["magnitude"] for record in exporter.writer.records] == pytest.approx(
        [5**0.5, 14**0.5]
    )
    assert all(record.is_projection for record in exporter.writer.records)


def test_structured_selection_controls_channel_acceptance() -> None:
    exporter = CsvExporter(select=["x=/pose.x"])
    schema = SimpleNamespace(name="test_msgs/Pose")

    assert exporter.accepts(SimpleNamespace(topic="/pose"), schema)  # type: ignore[arg-type]
    assert not exporter.accepts(SimpleNamespace(topic="/other"), schema)  # type: ignore[arg-type]


def test_export_csv_select_writes_only_named_paths_and_timestamps(tmp_path):
    src = tmp_path / "src.mcap"
    _make_pose_mcap(src, num_messages=2)

    out = tmp_path / "out"
    rc = export_csv(
        str(src),
        out,
        select=["magnitude=/pose.@norm"],
    )

    assert rc == 0
    with next(out.glob("*.csv")).open(newline="") as file:
        rows = list(DictReader(file))
    assert list(rows[0]) == ["_log_time_ns", "_publish_time_ns", "magnitude"]
    assert float(rows[0]["magnitude"]) == pytest.approx(5**0.5)
    assert float(rows[1]["magnitude"]) == pytest.approx(14**0.5)


def test_export_csv_passes_cli_variables_to_selected_paths(tmp_path: Path) -> None:
    src = tmp_path / "src.mcap"
    _make_pose_mcap(src, num_messages=3)
    out = tmp_path / "out"

    rc = export_csv(
        str(src),
        out,
        select=["x=/pose.x{>=$minimum}"],
        var=["minimum=1"],
    )

    assert rc == 0
    with next(out.glob("*.csv")).open(newline="") as file:
        rows = list(DictReader(file))
    assert [row["x"] for row in rows] == ["", "1.0", "2.0"]


@pytest.mark.parametrize(
    ("select", "message"),
    [
        (["missing=/missing.x"], "was not found"),
        (["bad=/pose.missing"], "Invalid path"),
        (["_log_time_ns=/pose.x"], "reserved"),
    ],
)
def test_export_csv_rejects_invalid_selection_before_creating_output(
    tmp_path: Path,
    select: list[str],
    message: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    src = tmp_path / "src.mcap"
    _make_pose_mcap(src, num_messages=1)

    out = tmp_path / "out"
    rc = export_csv(str(src), out, select=select)

    assert rc == 1
    assert message in caplog.text
    assert not out.exists()


def test_json_exporter_ndjson_line_count_matches_messages(tmp_path):
    src = tmp_path / "src.mcap"
    _make_pose_mcap(src, num_messages=4)

    out = tmp_path / "out"
    rc = run_export(file=str(src), output=out, exporter=JsonExporter())
    assert rc == 0

    ndjson_files = list(out.glob("*.ndjson"))
    assert len(ndjson_files) == 1
    lines = ndjson_files[0].read_text().strip().splitlines()
    assert len(lines) == 4
    record = json.loads(lines[0])
    assert "_log_time_ns" in record
    assert "data" in record


def test_json_exporter_inherits_structured_selection(tmp_path):
    src = tmp_path / "src.mcap"
    _make_pose_mcap(src, num_messages=1)
    exporter = JsonExporter(select=["magnitude=/pose.@norm"])

    out = tmp_path / "out"
    rc = run_export(
        file=str(src),
        output=out,
        exporter=exporter,
    )

    assert rc == 0
    record = json.loads(next(out.glob("*.ndjson")).read_text())
    assert list(record) == ["_log_time_ns", "_publish_time_ns", "magnitude"]
    assert record["magnitude"] == pytest.approx(5**0.5)


def test_json_exporter_applies_shared_time_window(tmp_path):
    src = tmp_path / "src.mcap"
    _make_pose_mcap(src, num_messages=5)

    out = tmp_path / "out"
    rc = run_export(
        file=str(src),
        output=out,
        exporter=JsonExporter(),
        message_filter=MessageFilterOptions.from_args(start="+1s", end="+3s"),
    )

    assert rc == 0
    records = [json.loads(line) for line in next(out.glob("*.ndjson")).read_text().splitlines()]
    assert [record["_log_time_ns"] for record in records] == [NS_TO_SEC, 2 * NS_TO_SEC]


def test_json_exporter_per_message_writes_one_file_per_message(tmp_path):
    src = tmp_path / "src.mcap"
    _make_pose_mcap(src, num_messages=3)

    out = tmp_path / "out"
    rc = run_export(file=str(src), output=out, exporter=JsonExporter(per_message=True))
    assert rc == 0

    per_topic_dir = out / "pose"
    assert per_topic_dir.is_dir()
    files = list(per_topic_dir.glob("*.json"))
    assert len(files) == 3


def test_json_exporter_per_message_disambiguates_duplicate_log_times(tmp_path):
    src = tmp_path / "src.mcap"
    _make_pose_mcap(src, num_messages=3, log_time_ns=42)

    out = tmp_path / "out"
    rc = run_export(
        file=str(src),
        output=out,
        exporter=JsonExporter(per_message=True),
        num_workers=1,
    )
    assert rc == 0

    files = sorted(p.name for p in (out / "pose").glob("*.json"))
    assert files == ["42.json", "42_000001.json", "42_000002.json"]


def test_json_exporter_per_message_force_cleans_topic_dir(tmp_path):
    src = tmp_path / "src.mcap"
    _make_pose_mcap(src, num_messages=3)

    out = tmp_path / "out"
    assert run_export(file=str(src), output=out, exporter=JsonExporter(per_message=True)) == 0
    assert len(list((out / "pose").glob("*.json"))) == 3

    _make_pose_mcap(src, num_messages=1)
    rc = run_export(
        file=str(src),
        output=out,
        exporter=JsonExporter(per_message=True),
        force=True,
    )
    assert rc == 0

    assert [p.name for p in (out / "pose").glob("*.json")] == ["0.json"]


def test_json_exporter_splits_same_topic_by_channel(tmp_path):
    src = tmp_path / "src.mcap"
    _make_same_topic_pose_mcap(src)

    out = tmp_path / "out"
    rc = run_export(file=str(src), output=out, exporter=JsonExporter(), num_workers=1)
    assert rc == 0

    files = sorted(out.glob("*.ndjson"))
    assert [p.name for p in files] == ["pose.ndjson", "pose_2.ndjson"]
    assert [len(p.read_text().strip().splitlines()) for p in files] == [1, 1]


@pytest.mark.skipif(
    not (FIXTURE_DIR / "image_compressed.mcap").exists(),
    reason="image_compressed.mcap fixture missing",
)
def test_image_exporter_passthrough_compressed(tmp_path):
    src = FIXTURE_DIR / "image_compressed.mcap"
    out = tmp_path / "out"
    rc = run_export(file=str(src), output=out, exporter=ImageExporter())
    assert rc == 0

    topic_dirs = [p for p in out.iterdir() if p.is_dir()]
    assert len(topic_dirs) == 1
    files = list(topic_dirs[0].iterdir())
    assert len(files) > 0
    # Default output format is native, so we keep original compressed extensions.
    assert all(p.suffix in {".jpg", ".png", ".webp", ".bin"} for p in files)


@pytest.mark.skipif(
    not (FIXTURE_DIR / "image_compressed.mcap").exists(),
    reason="image_compressed.mcap fixture missing",
)
def test_image_exporter_converts_compressed_to_target_format(tmp_path):
    src = FIXTURE_DIR / "image_compressed.mcap"
    out = tmp_path / "out"
    rc = run_export(file=str(src), output=out, exporter=ImageExporter(output_format="jpeg"))
    assert rc == 0

    topic_dirs = [p for p in out.iterdir() if p.is_dir()]
    assert len(topic_dirs) == 1
    files = list(topic_dirs[0].iterdir())
    assert len(files) > 0
    assert all(p.suffix == ".jpg" for p in files)


def _fake_pillow() -> SimpleNamespace:
    return SimpleNamespace(SAVE={"JPEG": object(), "PNG": object()})


def test_supported_image_formats_discovers_pillow_save_keys() -> None:
    pil = _fake_pillow()
    assert _supported_image_formats(pil) == frozenset({"jpeg", "jpg", "png"})


def test_resolve_raw_encoder_accepts_format_aliases() -> None:
    pil = _fake_pillow()
    extension, encode = _resolve_raw_encoder("JPG", pil_image=pil)
    assert extension == "jpg"
    assert callable(encode)

    extension, _encode = _resolve_raw_encoder("png", pil_image=pil)
    assert extension == "png"


def test_resolve_raw_encoder_rejects_unknown_alias() -> None:
    pil = _fake_pillow()
    with pytest.raises(TypeError, match="is not supported"):
        _resolve_raw_encoder("zlib", pil_image=pil)


def test_resolve_raw_encoder_rejects_unsupported_pillow_save_key() -> None:
    pil = _fake_pillow()
    with pytest.raises(TypeError, match="not supported by the installed Pillow build"):
        _resolve_raw_encoder("webp", pil_image=pil)


def test_compressed_format_to_extension_recognises_jpeg() -> None:
    assert _format_to_extension("rgb8; jpeg compressed bgr8") == "jpg"
    assert _format_to_extension("unknown") == "bin"


def test_csv_exporter_skips_blob_schemas_by_default():
    """An ``Image`` schema is in DEFAULT_BLOB_SCHEMAS — exporter should refuse it."""

    class _Schema:
        name = "sensor_msgs/msg/Image"

    channel = SimpleNamespace(topic="/camera")
    assert CsvExporter().accepts(channel, _Schema()) is False  # type: ignore[arg-type]
    assert CsvExporter(include_blobs=True).accepts(channel, _Schema()) is True  # type: ignore[arg-type]


def test_raw_image_to_pil_honors_padded_row_step() -> None:
    # 2x2 rgb8 with 4-byte-aligned step=8 (2 padding bytes per row)
    data = bytes([255, 0, 0, 0, 255, 0, 0, 0, 0, 0, 255, 255, 255, 0, 0, 0])
    raw_img = SimpleNamespace(width=2, height=2, encoding="rgb8", step=8, data=data)
    img = _raw_image_to_pil(raw_img)
    assert img.getpixel((0, 0)) == (255, 0, 0)
    assert img.getpixel((1, 0)) == (0, 255, 0)
    assert img.getpixel((0, 1)) == (0, 0, 255)
    assert img.getpixel((1, 1)) == (255, 255, 0)


@pytest.mark.parametrize("step", [0, 2])
def test_raw_image_to_pil_reads_packed_rows_when_step_is_too_small(step: int, caplog) -> None:
    data = bytes([255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 0])
    raw_img = SimpleNamespace(width=2, height=2, encoding="rgb8", step=step, data=data)
    img = _raw_image_to_pil(raw_img)
    assert [img.getpixel((x, y)) for y in range(2) for x in range(2)] == [
        (255, 0, 0),
        (0, 255, 0),
        (0, 0, 255),
        (255, 255, 0),
    ]
    assert ("too small" in caplog.text) is (step > 0)
