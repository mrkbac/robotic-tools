"""Exit-code contract for `pymcap-cli recover`.

0 = full recovery, 3 = recovered but the input was truncated/corrupt so data was lost,
1 = nothing recoverable.
"""

from pathlib import Path

import pytest
import small_mcap
from pymcap_cli.cmd import filter_cmd, recover_cmd
from pymcap_cli.cmd._cli_options import CompressionName
from pymcap_cli.cmd.recover_inplace_cmd import recover_inplace


def _message_stream(path: Path) -> list[tuple[str, int, int, bytes]]:
    """Ordered (topic, log_time, publish_time, data) for every message — an oracle read
    independently of the recover code under test."""
    with path.open("rb") as stream:
        return [
            (channel.topic, message.log_time, message.publish_time, bytes(message.data))
            for _schema, channel, message in small_mcap.read_message(stream)
        ]


def test_recover_always_decode_preserves_every_message(simple_mcap: Path, tmp_path: Path):
    # --always-decode-chunk decodes and re-encodes every chunk (the parallel worker path);
    # the recovered output must carry byte-identical messages in the same order.
    output = tmp_path / "out.mcap"
    exit_code = recover_cmd.recover(
        file=str(simple_mcap), output=output, always_decode_chunk=True, force=True
    )
    assert exit_code == 0
    assert _message_stream(output) == _message_stream(simple_mcap)


def test_recover_full_input_returns_zero(simple_mcap: Path, tmp_path: Path):
    output = tmp_path / "out.mcap"
    assert recover_cmd.recover(file=str(simple_mcap), output=output, force=True) == 0


def test_recover_truncated_input_returns_three(truncated_mcap: Path, tmp_path: Path):
    output = tmp_path / "out.mcap"
    assert recover_cmd.recover(file=str(truncated_mcap), output=output, force=True) == 3


def test_recover_unrecoverable_input_returns_one(tmp_path: Path):
    corrupt = tmp_path / "corrupt.mcap"
    corrupt.write_bytes(b"\x89MCAP0\r\n" + b"\x00" * 8)  # magic only, no recoverable records
    output = tmp_path / "out.mcap"
    assert recover_cmd.recover(file=str(corrupt), output=output, force=True) == 1


def test_recover_inplace_preserves_valid_chunked_mcap(simple_mcap: Path, tmp_path: Path) -> None:
    copy_path = tmp_path / "valid.mcap"
    copy_path.write_bytes(simple_mcap.read_bytes())
    expected = _message_stream(copy_path)

    assert recover_inplace(str(copy_path), force=True) == 0
    assert _message_stream(copy_path) == expected


def _write_chunked_mcap(
    path: Path,
    *,
    enable_crcs: bool = True,
    compression: small_mcap.CompressionType = small_mcap.CompressionType.NONE,
) -> list[small_mcap.ChunkIndex]:
    """Ten messages in several chunks, so that a test can damage one of them."""
    with path.open("wb") as stream:
        writer = small_mcap.McapWriter(
            stream,
            chunk_size=1000,
            compression=compression,
            enable_crcs=enable_crcs,
        )
        writer.start()
        writer.add_schema(1, "std_msgs/String", "json", b"{}")
        writer.add_channel(1, "/imu", "json", 1)
        for i in range(10):
            writer.add_message(1, i, bytes([65 + i]) * 600, i)
        writer.finish()
    with path.open("rb") as stream:
        summary = small_mcap.get_summary(stream)
    assert summary is not None
    assert len(summary.chunk_indexes) > 3
    return summary.chunk_indexes


@pytest.mark.parametrize("compression", ["none", "zstd"])
def test_recover_drops_and_reports_chunk_with_wrong_crc(
    tmp_path: Path, compression: CompressionName
):
    source = tmp_path / "in.mcap"
    _write_chunked_mcap(source)
    intact = _message_stream(source)
    source.write_bytes(source.read_bytes().replace(b"E" * 600, b"E" * 300 + bytes(300)))

    output = tmp_path / "out.mcap"
    exit_code = recover_cmd.recover(
        file=str(source), output=output, compression=compression, force=True
    )

    assert exit_code == 3
    recovered = _message_stream(output)
    assert 0 < len(recovered) < len(intact)
    assert all(message in intact for message in recovered)


def test_recover_drops_unparsable_chunk_without_crc(tmp_path: Path):
    source = tmp_path / "in.mcap"
    damaged = _write_chunked_mcap(source, enable_crcs=False)[1]
    intact = _message_stream(source)
    data = bytearray(source.read_bytes())
    chunk_end = damaged.chunk_start_offset + damaged.chunk_length
    data[chunk_end - 700 : chunk_end] = b"\xff" * 700
    source.write_bytes(data)

    output = tmp_path / "out.mcap"
    exit_code = recover_cmd.recover(file=str(source), output=output, compression="none", force=True)

    assert exit_code == 3
    recovered = _message_stream(output)
    assert 0 < len(recovered) < len(intact)
    assert all(message in intact for message in recovered)


@pytest.mark.parametrize("always_decode_chunk", [False, True])
@pytest.mark.parametrize("compression", ["zstd", "lz4"])
def test_recover_continues_after_chunk_that_cannot_be_decompressed(
    tmp_path: Path, compression: CompressionName, always_decode_chunk: bool
):
    source = tmp_path / "in.mcap"
    damaged = _write_chunked_mcap(source, compression=small_mcap.CompressionType(compression))[1]
    intact = _message_stream(source)
    data = bytearray(source.read_bytes())
    chunk_end = damaged.chunk_start_offset + damaged.chunk_length
    data[chunk_end - damaged.compressed_size : chunk_end] = bytes(damaged.compressed_size)
    source.write_bytes(data)

    output = tmp_path / "out.mcap"
    exit_code = recover_cmd.recover(
        file=str(source),
        output=output,
        compression=compression,
        always_decode_chunk=always_decode_chunk,
        force=True,
    )

    assert exit_code == 3
    recovered = _message_stream(output)
    assert recovered[-1] == intact[-1]
    assert 0 < len(recovered) < len(intact)
    assert all(message in intact for message in recovered)


def test_recover_continues_after_chunk_with_damaged_header(tmp_path: Path):
    source = tmp_path / "in.mcap"
    damaged = _write_chunked_mcap(source)[1]
    intact = _message_stream(source)
    data = bytearray(source.read_bytes())
    # Record header (9), two times (16), uncompressed size (8), and CRC (4) come before
    # the length of the compression name.
    length_offset = damaged.chunk_start_offset + 9 + 16 + 8 + 4
    data[length_offset : length_offset + 4] = b"\xff" * 4
    source.write_bytes(data)

    output = tmp_path / "out.mcap"
    exit_code = recover_cmd.recover(file=str(source), output=output, force=True)

    assert exit_code == 3
    in_damaged = range(damaged.message_start_time, damaged.message_end_time + 1)
    assert _message_stream(output) == [m for m in intact if m[1] not in in_damaged]


def test_filter_still_fails_on_chunk_that_cannot_be_decompressed(tmp_path: Path):
    source = tmp_path / "in.mcap"
    damaged = _write_chunked_mcap(source, compression=small_mcap.CompressionType.ZSTD)[1]
    data = bytearray(source.read_bytes())
    chunk_end = damaged.chunk_start_offset + damaged.chunk_length
    data[chunk_end - damaged.compressed_size : chunk_end] = bytes(damaged.compressed_size)
    source.write_bytes(data)

    # A start inside the damaged chunk, so that it has to be decoded.
    start = str(damaged.message_end_time)
    assert damaged.message_start_time < damaged.message_end_time
    exit_code = filter_cmd.filter_cmd(
        file=str(source), output=tmp_path / "out.mcap", start=start, force=True
    )

    assert exit_code == 1


def test_recover_copies_intact_chunks_unchanged(simple_mcap: Path, tmp_path: Path):
    output = tmp_path / "out.mcap"
    recover_cmd.recover(file=str(simple_mcap), output=output, force=True)

    def chunks(path: Path) -> list[small_mcap.Chunk]:
        with path.open("rb") as stream:
            return [
                record
                for record in small_mcap.stream_reader(stream, emit_chunks=True)
                if isinstance(record, small_mcap.Chunk)
            ]

    assert chunks(output) == chunks(simple_mcap)
