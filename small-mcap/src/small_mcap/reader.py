import bisect
import heapq
import io
import itertools
import struct
import sys
import threading
import zlib
from collections.abc import Callable, Generator, Iterable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, replace
from functools import cached_property
from operator import attrgetter, itemgetter
from typing import IO, TYPE_CHECKING, Any, Literal, Protocol, cast, overload

from small_mcap.exceptions import (
    ChannelNotFoundError,
    CRCValidationError,
    EndOfFileError,
    IllegalOpcodeInChunkError,
    InvalidHeaderError,
    InvalidMagicError,
    RecordLengthLimitExceededError,
    SchemaNotFoundError,
    SeekRequiredError,
    UnsupportedCompressionError,
)
from small_mcap.records import (
    MAGIC,
    MAGIC_SIZE,
    OPCODE_AND_LEN_STRUCT,
    OPCODE_TO_RECORD,
    Attachment,
    AttachmentIndex,
    Channel,
    Chunk,
    ChunkIndex,
    DataEnd,
    Footer,
    Header,
    LazyChunk,
    McapRecord,
    Message,
    MessageIndex,
    Metadata,
    MetadataIndex,
    Opcode,
    Schema,
    Statistics,
    Summary,
    SummaryOffset,
)
from small_mcap.remapper import Remapper

if TYPE_CHECKING:
    from lz4.frame import decompress as lz4_decompress
else:
    try:
        from lz4.frame import decompress as lz4_decompress
    except ImportError:
        lz4_decompress = None

# zstd backend dispatch — Python 3.14 ships `compression.zstd` in the stdlib;
# older interpreters use the third-party `zstandard` package. Either may be
# absent (zstd is an optional extra).
_zstd_decompress: Callable[[bytes | memoryview, int], bytes] | None

if TYPE_CHECKING:
    _zstd_decompress = None
else:
    try:
        from compression import zstd as _stdlib_zstd

        def _zstd_decompress(data: bytes | memoryview, _expected_size: int) -> bytes:
            return _stdlib_zstd.decompress(data)
    except ImportError:
        try:
            from zstandard import ZstdDecompressor

            # Per-thread decompressor cache — `_decompress_data_threadsafe` runs on
            # a `ThreadPoolExecutor` worker pool, and `ZstdDecompressor()` is
            # expensive to construct relative to a single chunk decode.
            _zstd_tls = threading.local()

            def _zstd_decompress(data: bytes | memoryview, expected_size: int) -> bytes:
                decompressor = getattr(_zstd_tls, "decompressor", None)
                if decompressor is None:
                    decompressor = ZstdDecompressor()
                    _zstd_tls.decompressor = decompressor
                return decompressor.decompress(data, max_output_size=max(expected_size, 1))
        except ImportError:
            _zstd_decompress = None


_OPCODE_SIZE = 1
_RECORD_LENGTH_SIZE = 8
_RECORD_HEADER_SIZE = _OPCODE_SIZE + _RECORD_LENGTH_SIZE
_FOOTER_SIZE = _RECORD_HEADER_SIZE + 8 + 8 + 4
# Fixed-size prefix of a Message record: channel_id + sequence + log_time + publish_time.
_MESSAGE_STRUCT = Message._STRUCT  # noqa: SLF001 - reuse the record's compiled struct
_MESSAGE_HEADER_SIZE = _MESSAGE_STRUCT.size

# Limits and defaults
_RECORD_SIZE_LIMIT = 4 * 2**30  # 4 GiB - maximum size for a single record

# Type aliases for stream_reader return types
# Records that come from inside chunks when emit_chunks=False
ChunkContentRecord = Channel | Message | Schema

# Records that are never filtered (except Chunk and MessageIndex which are conditional)
NonChunkRecord = (
    Header
    | Attachment
    | AttachmentIndex
    | ChunkIndex
    | DataEnd
    | Footer
    | Metadata
    | MetadataIndex
    | Statistics
    | SummaryOffset
)


_MessageTuple = tuple[Schema | None, Channel, Message]
_ReaderReturnType = Generator[_MessageTuple, None, None]
_ShouldIncludeType = Callable[[Channel, Schema | None], bool]


@dataclass(frozen=True, slots=True)
class _LoadedChunk:
    chunk: Chunk | None
    message_indexes: tuple[MessageIndex, ...]
    decompressed_data: bytes | memoryview | None = None


_ChunkLoader = Callable[[ChunkIndex, bool], _LoadedChunk]


@dataclass(frozen=True, slots=True)
class ReadRecordResult:
    """One complete record read transactionally from a seekable stream."""

    opcode: int
    record: McapRecord | None
    header: bytes
    body: bytes
    start_offset: int
    end_offset: int


def try_read_record(
    stream: IO[bytes],
    *,
    record_size_limit: int = _RECORD_SIZE_LIMIT,
) -> ReadRecordResult | None:
    """Read one complete record or restore the starting offset on a short read."""
    start_offset = stream.tell()
    header = stream.read(_RECORD_HEADER_SIZE)
    if len(header) < _RECORD_HEADER_SIZE:
        stream.seek(start_offset)
        return None
    opcode, length = OPCODE_AND_LEN_STRUCT.unpack(header)
    if length > record_size_limit:
        stream.seek(start_offset)
        raise RecordLengthLimitExceededError(opcode, length, record_size_limit)
    body = stream.read(length)
    if len(body) < length:
        stream.seek(start_offset)
        return None
    record_cls = OPCODE_TO_RECORD.get(opcode)
    record = record_cls.read(memoryview(body)) if record_cls is not None else None
    return ReadRecordResult(
        opcode=opcode,
        record=record,
        header=header,
        body=body,
        start_offset=start_offset,
        end_offset=stream.tell(),
    )


def _get_chunk_data_stream(chunk: Chunk, validate_crc: bool = False) -> bytes | memoryview:
    if not isinstance(chunk.compression, str):
        raise UnsupportedCompressionError(
            f"compression must be a string, got {type(chunk.compression).__name__}"
        )

    data = _decompress_data_threadsafe(chunk)

    if validate_crc and chunk.uncompressed_crc != 0:
        calculated_crc = zlib.crc32(data)
        if calculated_crc != chunk.uncompressed_crc:
            raise CRCValidationError(
                expected=chunk.uncompressed_crc,
                actual=calculated_crc,
                record=chunk,
            )

    return data


def _validate_attachment_crc(record_data: bytes | memoryview, record: Attachment) -> None:
    crc_offset = (
        16
        + 4
        + len(record.name.encode())
        + 4
        + len(record.media_type.encode())
        + 8
        + len(record.data)
    )
    expected = struct.unpack_from("<I", record_data, crc_offset)[0]
    if expected == 0:
        return
    actual = zlib.crc32(record_data[:crc_offset])
    if actual != expected:
        raise CRCValidationError(expected=expected, actual=actual, record=record)


def _iter_chunk_record_data(
    data: bytes | memoryview,
) -> Iterable[tuple[int, memoryview]]:
    view = memoryview(data)
    pos = 0

    while pos < len(view):
        opcode, length = OPCODE_AND_LEN_STRUCT.unpack_from(view, pos)
        pos += _RECORD_HEADER_SIZE
        record_data_end = pos + length
        if record_data_end > len(view):
            raise struct.error("Chunk record length exceeds decompressed chunk data")
        yield opcode, view[pos:record_data_end]
        pos = record_data_end


def _breakup_chunk_data(data: bytes | memoryview) -> Iterable[McapRecord]:
    for opcode, record_data in _iter_chunk_record_data(data):
        if opcode == Opcode.MESSAGE:
            yield Message.read(record_data)
        elif opcode == Opcode.CHANNEL:
            yield Channel.read(record_data)
        elif opcode == Opcode.SCHEMA:
            yield Schema.read(record_data)
        elif opcode not in OPCODE_TO_RECORD:
            continue
        else:
            raise IllegalOpcodeInChunkError(opcode)


def breakup_chunk(chunk: Chunk, validate_crc: bool = False) -> Iterable[McapRecord]:
    """Decompress a chunk and yield its individual records.

    Chunks may only contain Schema, Channel, and Message records per the MCAP spec.

    Args:
        chunk: The chunk to decompress and iterate over.
        validate_crc: Whether to validate the chunk's CRC32 checksum.

    Yields:
        Schema, Channel, and Message records from the chunk.

    Raises:
        IllegalOpcodeInChunkError: If a record with an illegal opcode is found in the chunk.
        CRCValidationError: If validate_crc is True and the CRC doesn't match.
        UnsupportedCompressionError: If the chunk uses an unsupported compression type.
    """
    yield from _breakup_chunk_data(_get_chunk_data_stream(chunk, validate_crc=validate_crc))


def _breakup_chunk_definitions(
    chunk: Chunk, validate_crc: bool = False
) -> Iterable[Schema | Channel]:
    """Decode definitions without materializing skipped Message records."""
    data = _get_chunk_data_stream(chunk, validate_crc=validate_crc)
    yield from _breakup_chunk_definition_data(data)


def _breakup_chunk_definition_data(data: bytes | memoryview) -> Iterable[Schema | Channel]:
    for opcode, record_data in _iter_chunk_record_data(data):
        if opcode == Opcode.SCHEMA:
            yield Schema.read(record_data)
        elif opcode == Opcode.CHANNEL:
            yield Channel.read(record_data)
        elif opcode not in OPCODE_TO_RECORD:
            continue
        elif opcode != Opcode.MESSAGE:
            raise IllegalOpcodeInChunkError(opcode)


def _breakup_chunk_data_with_indexes(
    data: bytes | memoryview,
    message_indexes: Iterable[MessageIndex],
    reverse: bool = False,
) -> Iterable[McapRecord]:
    # materialize for truthy emptiness check
    message_indexes = list(message_indexes)
    if not message_indexes:
        return

    view = memoryview(data)

    offsets_iter: Iterable[int]
    has_nonmonotonic_index = reverse and any(
        any(left > right for left, right in itertools.pairwise(index.timestamps))
        for index in message_indexes
    )
    if has_nonmonotonic_index:
        offsets_iter = (
            offset
            for _timestamp, offset in sorted(
                itertools.chain.from_iterable(
                    zip(index.timestamps, index.offsets, strict=True) for index in message_indexes
                ),
                key=itemgetter(0),
                reverse=True,
            )
        )
    elif len(message_indexes) == 1:
        # Fast path: single channel - direct iteration, no heap needed
        idx = message_indexes[0]
        offsets_iter = reversed(idx.offsets) if reverse else idx.offsets
    elif reverse:
        offsets_iter = (
            o
            for _, o in heapq.merge(
                *(
                    zip(reversed(x.timestamps), reversed(x.offsets), strict=True)
                    for x in message_indexes
                ),
                key=itemgetter(0),
                reverse=True,
            )
        )
    else:
        offsets_iter = (
            o
            for _, o in heapq.merge(
                *(zip(x.timestamps, x.offsets, strict=True) for x in message_indexes),
                key=itemgetter(0),
            )
        )

    for offset in offsets_iter:
        pos = offset
        opcode, length = OPCODE_AND_LEN_STRUCT.unpack_from(view, pos)
        pos += _RECORD_HEADER_SIZE
        record_data_end = pos + length
        record_data = view[pos:record_data_end]
        try:
            record_data[length - 1]
        except IndexError as exc:
            raise struct.error("Chunk record length exceeds decompressed chunk data") from exc
        if opcode == Opcode.MESSAGE:
            yield Message.read(record_data)
        else:
            raise IllegalOpcodeInChunkError(opcode)


def _breakup_chunk_with_indexes(
    chunk: Chunk,
    message_indexes: Iterable[MessageIndex],
    validate_crc: bool = False,
    reverse: bool = False,
) -> Iterable[McapRecord]:
    data = _get_chunk_data_stream(chunk, validate_crc=validate_crc)
    yield from _breakup_chunk_data_with_indexes(data, message_indexes, reverse)


def _breakup_chunk_definitions_and_indexes(
    chunk: Chunk,
    message_indexes: Iterable[MessageIndex],
    known_channel_ids: set[int],
    validate_crc: bool = False,
) -> Iterable[McapRecord]:
    """Decode all definitions and only the indexed Message records requested."""
    data = _get_chunk_data_stream(chunk, validate_crc=validate_crc)
    available_channel_ids = set(known_channel_ids)
    for opcode, record_data in _iter_chunk_record_data(data):
        if opcode == Opcode.CHANNEL:
            available_channel_ids.add(Channel.read(record_data).id)
        elif opcode == Opcode.MESSAGE:
            channel_id = struct.unpack_from("<H", record_data)[0]
            if channel_id not in available_channel_ids:
                raise ChannelNotFoundError(channel_id)
    yield from _breakup_chunk_definition_data(data)
    yield from _breakup_chunk_data_with_indexes(data, message_indexes)


def _read_chunk_and_indexes(data: bytes | memoryview) -> tuple[Chunk, list[MessageIndex]]:
    view = memoryview(data)
    # Read the chunk record header (opcode + length)
    opcode, chunk_length = OPCODE_AND_LEN_STRUCT.unpack_from(view, 0)
    pos = _RECORD_HEADER_SIZE

    chunk = Chunk.read(view[pos : pos + chunk_length])
    pos += chunk_length

    # Read message index records that follow the chunk
    message_indexes: list[MessageIndex] = []
    while pos < len(view):
        opcode, length = OPCODE_AND_LEN_STRUCT.unpack_from(view, pos)
        pos += _RECORD_HEADER_SIZE
        record_data_end = pos + length

        if opcode == Opcode.MESSAGE_INDEX:
            message_index = MessageIndex.read(view[pos:record_data_end])
            message_indexes.append(message_index)

        pos = record_data_end

    return chunk, message_indexes


@overload
def stream_reader(
    stream: IO[bytes],
    *,
    skip_magic: bool = False,
    validate_crc: bool = False,
    emit_chunks: Literal[True] = ...,
    lazy_chunks: Literal[True] = ...,
    allow_incomplete: bool = False,
) -> Iterable[NonChunkRecord | LazyChunk | MessageIndex]: ...


@overload
def stream_reader(
    stream: IO[bytes],
    *,
    skip_magic: bool = False,
    validate_crc: bool = False,
    emit_chunks: Literal[True] = ...,
    lazy_chunks: Literal[False] = ...,
    allow_incomplete: bool = False,
) -> Iterable[NonChunkRecord | Chunk | MessageIndex]: ...


@overload
def stream_reader(
    stream: IO[bytes],
    *,
    skip_magic: bool = False,
    validate_crc: bool = False,
    emit_chunks: Literal[False] = ...,
    lazy_chunks: Literal[False] = ...,
    allow_incomplete: bool = False,
) -> Iterable[NonChunkRecord | ChunkContentRecord]: ...


def stream_reader(
    stream: IO[bytes],
    *,
    skip_magic: bool = False,
    validate_crc: bool = False,
    emit_chunks: bool = False,
    lazy_chunks: bool = False,
    allow_incomplete: bool = False,
) -> Iterable[McapRecord] | Iterable[McapRecord | LazyChunk]:
    """Low-level iterator that yields every record from an MCAP byte stream.

    Records are yielded in file order. When ``emit_chunks`` is False (default),
    Chunk records are automatically decompressed and their inner Schema, Channel,
    and Message records are yielded instead.

    Args:
        stream: A readable binary stream positioned at the start of the MCAP data
            (or just after the magic bytes if ``skip_magic`` is True).
        skip_magic: If True, skip validation of the leading magic bytes.
        validate_crc: If True, validate CRC checksums on attachments, chunks, and the data section.
        emit_chunks: If True, yield Chunk (or LazyChunk) and MessageIndex records
            directly instead of breaking them up into their contents.
        lazy_chunks: If True (requires ``emit_chunks=True``), yield LazyChunk records
            that defer decompression until explicitly requested.
        allow_incomplete: If True, gracefully stop iteration when the stream is
            truncated instead of raising EndOfFileError.

    Yields:
        McapRecord instances in file order.
    """
    checksum = 0

    def read(n: int) -> memoryview:
        data = stream.read(n)
        if len(data) < n:
            raise EndOfFileError
        if validate_crc and not skip_magic and not lazy_chunks:
            nonlocal checksum
            checksum = zlib.crc32(data, checksum)
        return memoryview(data)

    cached_pos = stream.tell() if lazy_chunks else 0

    if not skip_magic:
        magic = read(MAGIC_SIZE)
        if magic != MAGIC:
            raise InvalidMagicError(magic)
        cached_pos += MAGIC_SIZE

    while True:
        try:
            checksum_before_read = checksum
            opcode, length = OPCODE_AND_LEN_STRUCT.unpack(read(_RECORD_HEADER_SIZE))
        except EndOfFileError:
            if allow_incomplete:
                return
            raise

        if length > _RECORD_SIZE_LIMIT:
            raise RecordLengthLimitExceededError(opcode, length, _RECORD_SIZE_LIMIT)

        record_start = cached_pos
        cached_pos += _RECORD_HEADER_SIZE

        # Handle lazy chunk loading when requested
        record: McapRecord | LazyChunk | None
        if opcode == Opcode.CHUNK and emit_chunks and lazy_chunks:
            record = LazyChunk.read_from_stream(stream, record_start, length)
            cached_pos = stream.tell()
        else:
            try:
                cached_pos += length
                record_data = read(length)
            except EndOfFileError:
                if allow_incomplete:
                    return
                raise

            if record_cls := OPCODE_TO_RECORD.get(opcode):
                record = record_cls.read(record_data)
                if validate_crc and opcode == Opcode.ATTACHMENT:
                    _validate_attachment_crc(record_data, cast("Attachment", record))
            else:
                record = None  # Unknown record type, skip it.

        if record is None:
            continue

        # Dispatch on the opcode int we already decoded; isinstance against the
        # McapRecord ABC hits ABCMeta.__instancecheck__, which dominates the
        # main-thread cost on index-heavy files (tens of thousands of records).
        if validate_crc and not skip_magic and not lazy_chunks and opcode == Opcode.DATA_END:
            data_end = cast("DataEnd", record)
            if data_end.data_section_crc not in (0, checksum_before_read):
                raise CRCValidationError(
                    expected=data_end.data_section_crc,
                    actual=checksum_before_read,
                    record=data_end,
                )

        if opcode == Opcode.CHUNK and not emit_chunks:
            yield from breakup_chunk(cast("Chunk", record), validate_crc)
        elif opcode == Opcode.MESSAGE_INDEX and not emit_chunks:
            pass  # skip when breaking up chunks
        elif opcode == Opcode.FOOTER:
            yield record
            if not skip_magic:
                magic = read(MAGIC_SIZE)
                if magic != MAGIC:
                    raise InvalidMagicError(magic)
            break
        else:
            yield record


def _read_summary_from_iterable(stream_reader: Iterable[McapRecord | LazyChunk]) -> Summary | None:
    """read summary records from an MCAP stream reader, collecting them into a Summary."""
    summary = Summary()
    for record in stream_reader:
        if isinstance(record, ChunkIndex):
            summary.chunk_indexes.append(record)
        elif isinstance(record, Channel):
            summary.channels[record.id] = record
        elif isinstance(record, Schema):
            summary.schemas[record.id] = record
        elif isinstance(record, AttachmentIndex):
            summary.attachment_indexes.append(record)
        elif isinstance(record, MetadataIndex):
            summary.metadata_indexes.append(record)
        elif isinstance(record, Statistics):
            summary.statistics = record
        elif isinstance(record, Footer):
            # There is no summary!
            if record.summary_start == 0:
                return None
            return summary
    return summary


def get_summary(stream: IO[bytes]) -> Summary | None:
    """Get the start and end indexes of each chunk in the stream."""
    if not stream.seekable():
        return None
    try:
        stream.seek(-MAGIC_SIZE, io.SEEK_END)
        magic = stream.read(MAGIC_SIZE)
        if magic != MAGIC:
            return None
        stream.seek(-(_FOOTER_SIZE + MAGIC_SIZE), io.SEEK_END)
        footer = next(iter(stream_reader(stream, skip_magic=True)))
        if not isinstance(footer, Footer):
            return None
        if footer.summary_start == 0:
            return None
        stream.seek(footer.summary_start, io.SEEK_SET)
        return _read_summary_from_iterable(stream_reader(stream, skip_magic=True))
    except (OSError, StopIteration, EndOfFileError, InvalidMagicError):
        return None


def get_header(stream: IO[bytes]) -> Header:
    if stream.seekable():
        stream.seek(0, io.SEEK_SET)

    header = next(iter(stream_reader(stream, skip_magic=False)))
    if not isinstance(header, Header):
        raise InvalidHeaderError(type(header))
    return header


def read_attachment(
    stream: IO[bytes], index: AttachmentIndex, *, validate_crc: bool = False
) -> Attachment:
    """Read a full Attachment record given its index.

    Args:
        stream: A seekable binary stream containing the MCAP data.
        index: The AttachmentIndex obtained from :func:`get_summary`.
        validate_crc: Whether to validate a nonzero attachment CRC.

    Returns:
        The deserialized Attachment record.
    """
    stream.seek(index.offset)
    if not validate_crc:
        return Attachment.read_record(stream)

    header = stream.read(9)
    if len(header) < 9:
        raise EndOfFileError("Not enough data to read attachment record header")
    opcode, length = OPCODE_AND_LEN_STRUCT.unpack(header)
    record_data = stream.read(length)
    if len(record_data) < length:
        raise EndOfFileError("Not enough data to read attachment record content")
    if opcode != Opcode.ATTACHMENT:
        raise ValueError(f"Expected opcode {Opcode.ATTACHMENT}, got {opcode}")
    try:
        attachment = Attachment.read(record_data)
    except struct.error as exc:
        raise EndOfFileError("Invalid or truncated attachment record content") from exc
    _validate_attachment_crc(record_data, attachment)
    return attachment


def read_metadata(stream: IO[bytes], index: MetadataIndex) -> Metadata:
    """Read a full Metadata record given its index.

    Args:
        stream: A seekable binary stream containing the MCAP data.
        index: The MetadataIndex obtained from :func:`get_summary`.

    Returns:
        The deserialized Metadata record.
    """
    stream.seek(index.offset)
    return Metadata.read_record(stream)


def _read_inner(
    reader: Iterable[McapRecord],
    should_include: _ShouldIncludeType,
    exclude_channels: set[int],
    start_time_ns: int,
    end_time_ns: int,
    schemas: dict[int, Schema] | None = None,
    channels: dict[int, Channel] | None = None,
) -> _ReaderReturnType:
    _schemas: dict[int, Schema] = schemas or {}
    _channels: dict[int, Channel] = channels or {}

    for record in reader:
        if isinstance(record, Message):
            channel = _channels.get(record.channel_id)
            if channel is None:
                raise ChannelNotFoundError(record.channel_id)
            if (
                (record.channel_id in exclude_channels)
                or (record.log_time < start_time_ns)
                or (record.log_time >= end_time_ns)
            ):
                continue
            schema = _schemas.get(channel.schema_id)
            yield (schema, channel, record)
        elif isinstance(record, Schema):
            _schemas[record.id] = record
        elif isinstance(record, Channel) and record.id not in _channels:  # New channel
            if record.schema_id != 0 and record.schema_id not in _schemas:
                raise SchemaNotFoundError(record.schema_id)
            _channels[record.id] = record
            if not should_include(_channels[record.id], _schemas.get(record.schema_id)):
                exclude_channels.add(record.id)


def _filter_message_index_by_time(
    message_index: MessageIndex,
    start_time_ns: int,
    end_time_ns: int,
) -> MessageIndex:
    """Filter a MessageIndex to only include records within the time range using binary search.

    Args:
        message_index: The MessageIndex to filter
        start_time_ns: Start time (inclusive) in nanoseconds
        end_time_ns: End time (exclusive) in nanoseconds

    Returns:
        A new MessageIndex with filtered records, or the original if no filtering needed
    """
    if not message_index.timestamps:
        return message_index

    timestamps = message_index.timestamps
    if any(left > right for left, right in itertools.pairwise(timestamps)):
        selected = [
            (timestamp, offset)
            for timestamp, offset in zip(timestamps, message_index.offsets, strict=True)
            if start_time_ns <= timestamp < end_time_ns
        ]
        return MessageIndex(
            message_index.channel_id,
            [timestamp for timestamp, _offset in selected],
            [offset for _timestamp, offset in selected],
        )

    # Check if we need to filter at all
    first_time = timestamps[0]
    last_time = timestamps[-1]

    if first_time >= start_time_ns and last_time < end_time_ns:
        # All records are within range, no filtering needed
        return message_index

    if last_time < start_time_ns or first_time >= end_time_ns:
        # No records are within range
        return MessageIndex(message_index.channel_id, [], [])

    # Binary search for start index (first record >= start_time_ns)
    start_idx = bisect.bisect_left(timestamps, start_time_ns)

    # Binary search for end index (first record >= end_time_ns)
    end_idx = bisect.bisect_left(timestamps, end_time_ns)

    # Return filtered MessageIndex
    return MessageIndex(
        message_index.channel_id,
        timestamps[start_idx:end_idx],
        message_index.offsets[start_idx:end_idx],
    )


def _filter_message_indices_by_time(
    message_index: Iterable[MessageIndex],
    start_time_ns: int,
    end_time_ns: int,
) -> Iterable[MessageIndex]:
    if start_time_ns == 0 and end_time_ns == sys.maxsize:
        yield from message_index
        return

    for mi in message_index:
        filtered_mi = _filter_message_index_by_time(mi, start_time_ns, end_time_ns)
        if filtered_mi.timestamps:
            yield filtered_mi


def _decompress_data_threadsafe(chunk: Chunk) -> bytes | memoryview:
    """Decompress chunk data using a thread-local decompressor (thread-safe)."""
    if chunk.compression == "zstd":
        if _zstd_decompress is None:
            raise UnsupportedCompressionError(
                "zstd compression used but neither compression.zstd nor zstandard is installed."
            )
        return _zstd_decompress(chunk.data, chunk.uncompressed_size)
    if chunk.compression == "lz4":
        if lz4_decompress is None:
            raise UnsupportedCompressionError(
                "lz4 compression used but lz4 module is not installed."
            )
        return lz4_decompress(chunk.data)
    if chunk.compression == "":
        return chunk.data
    raise UnsupportedCompressionError(f"Unknown compression type '{chunk.compression}'.")


def _yield_chunk_messages(
    chunk: Chunk,
    message_indexes: list[MessageIndex],
    exclude_channels: set[int],
    start_time_ns: int,
    end_time_ns: int,
    validate_crc: bool,
    reverse: bool,
) -> Iterable[McapRecord]:
    """Filter and yield records from a chunk using its message indexes."""
    if message_indexes:
        filtered: Iterable[MessageIndex] = (
            mi for mi in message_indexes if mi.channel_id not in exclude_channels
        )
        filtered = _filter_message_indices_by_time(filtered, start_time_ns, end_time_ns)
        yield from _breakup_chunk_with_indexes(chunk, filtered, validate_crc, reverse=reverse)
    else:
        yield from breakup_chunk(chunk, validate_crc=validate_crc)


def _yield_loaded_chunk_messages(
    loaded: _LoadedChunk,
    exclude_channels: set[int],
    start_time_ns: int,
    end_time_ns: int,
    validate_crc: bool,
    reverse: bool,
) -> Iterable[McapRecord]:
    if loaded.decompressed_data is None:
        assert loaded.chunk is not None
        yield from _yield_chunk_messages(
            loaded.chunk,
            list(loaded.message_indexes),
            exclude_channels,
            start_time_ns,
            end_time_ns,
            validate_crc,
            reverse,
        )
        return

    if loaded.message_indexes:
        filtered: Iterable[MessageIndex] = (
            index for index in loaded.message_indexes if index.channel_id not in exclude_channels
        )
        filtered = _filter_message_indices_by_time(filtered, start_time_ns, end_time_ns)
        yield from _breakup_chunk_data_with_indexes(
            loaded.decompressed_data,
            filtered,
            reverse,
        )
    else:
        yield from _breakup_chunk_data(loaded.decompressed_data)


def _predecompress_chunk(chunk: Chunk, validate_crc: bool) -> Chunk:
    """Decompress a Chunk record and defer optional CRC validation until consumption."""
    decompressed = _decompress_data_threadsafe(chunk)
    return Chunk(
        compression="",
        data=decompressed,
        message_start_time=chunk.message_start_time,
        message_end_time=chunk.message_end_time,
        uncompressed_crc=chunk.uncompressed_crc if validate_crc else 0,
        uncompressed_size=chunk.uncompressed_size,
    )


def _chunk_fully_excluded(chunk_index: ChunkIndex, exclude_channels: set[int]) -> bool:
    """Check if all channels in a chunk are excluded."""
    return bool(
        chunk_index.message_index_offsets
        and exclude_channels.issuperset(chunk_index.message_index_offsets)
    )


def _iter_seek_chunks(
    stream: IO[bytes],
    sorted_chunks: list[ChunkIndex],
) -> Iterable[tuple[Chunk, list[MessageIndex]]]:
    """Read raw chunk bytes from a seekable stream and parse into (Chunk, indexes) pairs."""
    for cidx in sorted_chunks:
        stream.seek(cidx.chunk_start_offset)
        raw = stream.read(cidx.chunk_length + cidx.message_index_length)
        yield _read_chunk_and_indexes(raw)


def _iter_stream_chunks(
    stream: IO[bytes],
    validate_crc: bool,
) -> Iterable[tuple[Chunk, list[MessageIndex]] | McapRecord]:
    """Yield (Chunk, indexes) tuples or standalone McapRecord from a sequential stream."""
    pending_chunk: Chunk | None = None
    pending_indexes: list[MessageIndex] = []
    for record in stream_reader(
        stream,
        emit_chunks=True,
        validate_crc=validate_crc,
        lazy_chunks=False,
        allow_incomplete=True,
    ):
        if not isinstance(record, MessageIndex) and pending_chunk is not None:
            yield (pending_chunk, pending_indexes)
            pending_chunk = None
            pending_indexes = []

        if isinstance(record, Chunk):
            pending_chunk = record
        elif isinstance(record, MessageIndex):
            if record.timestamps:
                pending_indexes.append(record)
        else:
            yield record

    if pending_chunk is not None:
        yield (pending_chunk, pending_indexes)


def _prefetch_chunks(
    items: Iterable[tuple[Chunk, list[MessageIndex]] | McapRecord],
    validate_crc: bool,
    num_workers: int,
    flush: Callable[[Chunk, list[MessageIndex]], Iterable[McapRecord]],
    *,
    flush_last: Callable[[Chunk, list[MessageIndex]], Iterable[McapRecord]] | None = None,
    should_predecompress: Callable[[Chunk], bool] | None = None,
) -> Iterable[McapRecord]:
    """Decompress chunks in parallel using a thread pool.

    The main thread iterates *items*. Tuples of (Chunk, list[MessageIndex])
    are submitted for decompression in worker threads. Standalone McapRecords
    are yielded immediately. At most *num_workers* futures are in-flight.
    """

    def _drain(
        future: Future[Chunk],
        message_indexes: list[MessageIndex],
        *,
        is_last: bool = False,
    ) -> Iterable[McapRecord]:
        chunk = future.result()
        cb = flush_last if is_last and flush_last is not None else flush
        yield from cb(chunk, message_indexes)

    with ThreadPoolExecutor(max_workers=num_workers) as pool:
        pending: list[tuple[Future[Chunk], list[MessageIndex]]] = []

        for item in items:
            if isinstance(item, tuple):
                chunk, message_indexes = cast("tuple[Chunk, list[MessageIndex]]", item)
                if should_predecompress is not None and not should_predecompress(chunk):
                    future: Future[Chunk] = Future()
                    future.set_result(chunk)
                else:
                    future = pool.submit(_predecompress_chunk, chunk, validate_crc)
                pending.append(
                    (
                        future,
                        message_indexes,
                    )
                )
                while len(pending) > num_workers:
                    yield from _drain(*pending.pop(0))
            else:
                while pending:
                    yield from _drain(*pending.pop(0))
                yield item

        # Drain remaining — last item gets flush_last if provided
        for i, (future, indexes) in enumerate(pending):
            is_last = i == len(pending) - 1
            yield from _drain(future, indexes, is_last=is_last)


def _read_message_seeking_unchunked(
    stream: IO[bytes],
    should_include: _ShouldIncludeType,
    start_time_ns: int,
    end_time_ns: int,
) -> _ReaderReturnType:
    """Fast path for seekable, unchunked, non-CRC reads.

    Scans the data section record-by-record and, for every Message that is
    filtered out by channel or time, seeks past its body instead of reading it.
    On files where most bytes belong to excluded topics this avoids copying —
    and, on a cold cache, fetching from disk — the vast majority of the file.

    Chunk records are decompressed and filtered normally — reached for chunked
    files with no usable summary, e.g. broken/truncated recordings — so output
    is always correct even without the per-message seek benefit.
    """
    schemas: dict[int, Schema] = {}
    channels: dict[int, Channel] = {}
    exclude_channels: set[int] = set()
    msg_struct = _MESSAGE_STRUCT
    read = stream.read
    seek = stream.seek

    magic = read(MAGIC_SIZE)
    if magic != MAGIC:
        raise InvalidMagicError(magic)

    def _register_channel(channel: Channel) -> None:
        if channel.id in channels:
            return
        if channel.schema_id != 0 and channel.schema_id not in schemas:
            raise SchemaNotFoundError(channel.schema_id)
        channels[channel.id] = channel
        if not should_include(channel, schemas.get(channel.schema_id)):
            exclude_channels.add(channel.id)

    while True:
        header = read(_RECORD_HEADER_SIZE)
        if len(header) < _RECORD_HEADER_SIZE:
            return  # truncated tail — stop gracefully, matching allow_incomplete
        opcode, length = OPCODE_AND_LEN_STRUCT.unpack(header)
        if length > _RECORD_SIZE_LIMIT:
            raise RecordLengthLimitExceededError(opcode, length, _RECORD_SIZE_LIMIT)

        if opcode == Opcode.MESSAGE:
            msg_header = read(_MESSAGE_HEADER_SIZE)
            if len(msg_header) < _MESSAGE_HEADER_SIZE:
                return
            channel_id, sequence, log_time, publish_time = msg_struct.unpack(msg_header)
            body_len = length - _MESSAGE_HEADER_SIZE
            channel = channels.get(channel_id)
            if channel is None:
                raise ChannelNotFoundError(channel_id)
            if (
                channel_id in exclude_channels
                or log_time < start_time_ns
                or log_time >= end_time_ns
            ):
                seek(body_len, io.SEEK_CUR)
                continue
            data = read(body_len)
            if len(data) < body_len:
                return
            yield (
                schemas.get(channel.schema_id),
                channel,
                Message(channel_id, sequence, log_time, publish_time, data),
            )
        elif opcode == Opcode.CHANNEL:
            body = read(length)
            if len(body) < length:
                return
            _register_channel(Channel.read(body))
        elif opcode == Opcode.SCHEMA:
            body = read(length)
            if len(body) < length:
                return
            schema = Schema.read(body)
            schemas[schema.id] = schema
        elif opcode == Opcode.CHUNK:
            body = read(length)
            if len(body) < length:
                return  # truncated chunk at the tail — stop gracefully
            # Chunked file with no usable summary — common for broken/truncated
            # recordings (crashed before the summary was written). Bodies live
            # inside the compressed chunk, so there is no per-message seek to
            # exploit; filter inline (a shared generator helper measurably
            # slows this per-record loop).
            for record in breakup_chunk(Chunk.read(body)):
                if isinstance(record, Message):
                    channel = channels.get(record.channel_id)
                    if channel is None:
                        raise ChannelNotFoundError(record.channel_id)
                    if (
                        record.channel_id in exclude_channels
                        or record.log_time < start_time_ns
                        or record.log_time >= end_time_ns
                    ):
                        continue
                    yield (schemas.get(channel.schema_id), channel, record)
                elif isinstance(record, Schema):
                    schemas[record.id] = record
                elif isinstance(record, Channel):
                    _register_channel(record)
        elif opcode in (Opcode.DATA_END, Opcode.FOOTER):
            # All messages live in the data section, which ends here. Stop before
            # re-scanning the summary's repeated channel/schema records.
            return
        else:
            seek(length, io.SEEK_CUR)


def _read_message_indexed(
    summary: Summary,
    should_include: _ShouldIncludeType,
    start_time_ns: int,
    end_time_ns: int,
    validate_crc: bool,
    reverse: bool,
    num_workers: int,
    load_chunk: _ChunkLoader,
    *,
    prefetch_stream: IO[bytes] | None = None,
) -> _ReaderReturnType:
    exclude_channels: set[int] = {
        channel.id
        for channel in summary.channels.values()
        if not should_include(channel, summary.schemas.get(channel.schema_id))
    }

    def _lazy_yield(index: ChunkIndex) -> Iterable[McapRecord | ChunkIndex]:
        yield index
        yield from _yield_loaded_chunk_messages(
            load_chunk(index, validate_crc),
            exclude_channels,
            start_time_ns,
            end_time_ns,
            validate_crc,
            reverse,
        )

    def in_time_range(chunk_start: int, chunk_end: int) -> bool:
        return chunk_start < end_time_ns and chunk_end >= start_time_ns

    # Filter and sort chunks that overlap with the time range
    sorted_chunks = sorted(
        (
            cidx
            for cidx in summary.chunk_indexes
            if not _chunk_fully_excluded(cidx, exclude_channels)
            and in_time_range(cidx.message_start_time, cidx.message_end_time)
        ),
        key=attrgetter("message_end_time") if reverse else attrgetter("message_start_time"),
        reverse=reverse,
    )
    if reverse and any(not chunk.message_index_offsets for chunk in sorted_chunks):
        raise SeekRequiredError("reverse=True requires MessageIndex records")

    # Check if chunks are non-overlapping
    # This is a common case for well-formed MCAP files
    if reverse:
        # In reverse: chunks sorted by end_time descending
        # Non-overlapping means prev starts >= current ends
        chunks_non_overlapping = all(
            prev.message_start_time >= current.message_end_time
            for prev, current in itertools.pairwise(sorted_chunks)
        )
    else:
        # In forward: chunks sorted by start_time ascending
        # Non-overlapping means prev ends <= current starts
        chunks_non_overlapping = all(
            prev.message_end_time <= current.message_start_time
            for prev, current in itertools.pairwise(sorted_chunks)
        )

    def _lazy_sort(item: McapRecord) -> int:
        if isinstance(item, Message):
            return item.log_time
        if isinstance(item, ChunkIndex):
            return item.message_end_time if reverse else item.message_start_time
        return 0  # Schema and Channel records should come before messages

    # If chunks don't overlap, we can yield sequentially without heap merging
    # This is more efficient as it avoids the heap overhead
    reader: Iterable[McapRecord]
    if chunks_non_overlapping and num_workers > 0 and prefetch_stream is not None:
        # Parallel prefetch: main thread reads raw bytes, workers decompress
        reader = _prefetch_chunks(
            _iter_seek_chunks(prefetch_stream, sorted_chunks),
            validate_crc,
            num_workers,
            flush=lambda chunk, indexes: _yield_chunk_messages(
                chunk,
                indexes,
                exclude_channels,
                start_time_ns,
                end_time_ns,
                validate_crc=validate_crc,
                reverse=reverse,
            ),
        )
    elif chunks_non_overlapping:
        lazy_iterables = (_lazy_yield(cidx) for cidx in sorted_chunks)
        # Chunks are ordered, no need for heap merge
        reader = itertools.chain.from_iterable(lazy_iterables)
    else:
        lazy_iterables = (_lazy_yield(cidx) for cidx in sorted_chunks)
        # Chunks overlap, use heap merge to maintain time order
        reader = heapq.merge(*lazy_iterables, key=_lazy_sort, reverse=reverse)

    yield from _read_inner(
        reader,
        should_include,
        exclude_channels,
        start_time_ns,
        end_time_ns,
        summary.schemas,
        summary.channels,
    )


def _indexed_channel_ids(chunk_indexes: Iterable[ChunkIndex]) -> set[int]:
    return {
        channel_id
        for chunk_index in chunk_indexes
        for channel_id in chunk_index.message_index_offsets
    }


def _has_definitions(summary: Summary, channel_ids: set[int]) -> bool:
    return all(
        (channel := summary.channels.get(channel_id)) is not None
        and (channel.schema_id == 0 or channel.schema_id in summary.schemas)
        for channel_id in channel_ids
    )


def _has_all_channels(summary: Summary) -> bool:
    if summary.statistics is None:
        return bool(summary.channels)
    return len(summary.channels) >= summary.statistics.channel_count


def _load_missing_definitions(
    stream: IO[bytes], summary: Summary, chunk_indexes: list[ChunkIndex], *, validate_crc: bool
) -> Summary:
    """Complete a summary written without repeated channels or schemas.

    Reads the data section only until every channel in ``chunk_indexes`` is defined, which is
    normally within the first chunk that uses it. A message whose channel is defined neither
    in the summary nor before it in the data section is an error, as in a sequential read.
    """
    channel_ids = _indexed_channel_ids(chunk_indexes) or set(summary.channels)
    if _has_definitions(summary, channel_ids):
        return summary

    completed = replace(summary, schemas=dict(summary.schemas), channels=dict(summary.channels))
    stream.seek(0, io.SEEK_SET)
    for record in stream_reader(stream, emit_chunks=True, lazy_chunks=True):
        contents: Iterable[McapRecord | LazyChunk]
        if isinstance(record, LazyChunk):
            contents = breakup_chunk(record.to_chunk(stream), validate_crc=validate_crc)
        elif isinstance(record, DataEnd):
            break
        else:
            contents = (record,)
        for item in contents:
            if isinstance(item, Schema):
                completed.schemas.setdefault(item.id, item)
            elif isinstance(item, Channel):
                if item.id in completed.channels:
                    continue
                if item.schema_id != 0 and item.schema_id not in completed.schemas:
                    raise SchemaNotFoundError(item.schema_id, topic=item.topic)
                completed.channels[item.id] = item
            elif isinstance(item, Message) and item.channel_id not in completed.channels:
                raise ChannelNotFoundError(item.channel_id)
        if _has_definitions(completed, channel_ids):
            break
    return completed


def _read_message_seeking(
    stream: IO[bytes],
    should_include: _ShouldIncludeType,
    start_time_ns: int,
    end_time_ns: int,
    validate_crc: bool,
    reverse: bool,
    num_workers: int,
) -> _ReaderReturnType:
    summary = get_summary(stream)
    if summary is not None and summary.chunk_indexes:
        requested_chunks = [
            index
            for index in summary.chunk_indexes
            if index.message_start_time < end_time_ns and index.message_end_time >= start_time_ns
        ]
        if not requested_chunks:
            return
        if not _has_all_channels(summary) and any(
            not index.message_index_offsets for index in requested_chunks
        ):
            # Nothing tells which channels a chunk without message indexes uses, so
            # their definitions can only be collected by reading in file order.
            summary = None
        else:
            summary = _load_missing_definitions(
                stream, summary, requested_chunks, validate_crc=validate_crc
            )
    # No usable summary or chunk indexes, or no channels to read the chunks with
    if summary is None or not summary.chunk_indexes or not summary.channels:
        # seek to start
        stream.seek(0, io.SEEK_SET)
        # Unchunked, seekable, no CRC: skip filtered message bodies with seek()
        # instead of reading the whole file. reverse/validate_crc need every byte,
        # so they keep the general path.
        if not reverse and not validate_crc:
            yield from _read_message_seeking_unchunked(
                stream, should_include, start_time_ns, end_time_ns
            )
            return
        yield from _read_message_non_seeking(
            stream, should_include, start_time_ns, end_time_ns, validate_crc, reverse, num_workers
        )
        return

    def load_chunk(index: ChunkIndex, _validate_crc: bool) -> _LoadedChunk:
        stream.seek(index.chunk_start_offset)
        raw = stream.read(index.chunk_length + index.message_index_length)
        chunk, message_indexes = _read_chunk_and_indexes(raw)
        return _LoadedChunk(chunk, tuple(message_indexes))

    yield from _read_message_indexed(
        summary,
        should_include,
        start_time_ns,
        end_time_ns,
        validate_crc,
        reverse,
        num_workers,
        load_chunk,
        prefetch_stream=stream,
    )


def _read_message_non_seeking(
    stream: IO[bytes],
    should_include: _ShouldIncludeType,
    start_time_ns: int,
    end_time_ns: int,
    validate_crc: bool,
    reverse: bool,
    num_workers: int = 0,
) -> _ReaderReturnType:
    if reverse:
        raise SeekRequiredError("reverse=True")

    exclude_channels: set[int] = set()
    seen_channels: set[int] = set()

    def in_time_range(chunk_start: int, chunk_end: int) -> bool:
        return chunk_start < end_time_ns and chunk_end >= start_time_ns

    def _flush_pending_chunk(
        chunk: Chunk,
        message_indexes: list[MessageIndex],
        *,
        force_full: bool = False,
    ) -> Iterable[McapRecord]:
        """Decompress and yield records from a pending chunk.

        Args:
            chunk: The chunk to flush.
            message_indexes: Associated message indexes (may be empty).
            force_full: If True, fully decode an included chunk because its indexes
                may be incomplete. An excluded terminal chunk is still skipped because
                it cannot define records used later in the stream.
        """
        if not in_time_range(chunk.message_start_time, chunk.message_end_time):
            if force_full:
                return
            channel_ids = {index.channel_id for index in message_indexes}
            if not message_indexes or channel_ids - seen_channels:
                yield from _breakup_chunk_definitions(chunk, validate_crc=validate_crc)
            return

        if force_full or not message_indexes:
            yield from breakup_chunk(chunk, validate_crc=validate_crc)
            return

        channel_ids = {index.channel_id for index in message_indexes}
        filtered = _filter_message_indices_by_time(
            (mi for mi in message_indexes if mi.channel_id not in exclude_channels),
            start_time_ns,
            end_time_ns,
        )
        if channel_ids - seen_channels:
            yield from _breakup_chunk_definitions_and_indexes(
                chunk, filtered, seen_channels, validate_crc
            )
        elif not channel_ids.issubset(exclude_channels):
            yield from _breakup_chunk_with_indexes(chunk, filtered, validate_crc)

    def _inner() -> Iterable[McapRecord]:
        pending_chunk: Chunk | None = None
        pending_message_indexes: list[MessageIndex] = []
        for record in stream_reader(
            stream,
            emit_chunks=True,
            validate_crc=validate_crc,
            lazy_chunks=False,
            allow_incomplete=True,
        ):
            if not isinstance(record, MessageIndex) and pending_chunk:
                yield from _flush_pending_chunk(pending_chunk, pending_message_indexes)
                pending_chunk = None
                pending_message_indexes.clear()

            if isinstance(record, Chunk):
                pending_chunk = record
            elif isinstance(record, MessageIndex):
                # Ignore empty MessageIndex records
                if record.timestamps:
                    pending_message_indexes.append(record)
            else:
                yield record

        if pending_chunk:
            # The stream ended immediately after a chunk or its partial index tail,
            # so we cannot know whether every MessageIndex arrived.
            yield from _flush_pending_chunk(pending_chunk, pending_message_indexes, force_full=True)

    def _inner_prefetch() -> Iterable[McapRecord]:
        yield from _prefetch_chunks(
            _iter_stream_chunks(stream, validate_crc),
            validate_crc,
            num_workers,
            flush=_flush_pending_chunk,
            flush_last=lambda c, mi: _flush_pending_chunk(c, mi, force_full=True),
            should_predecompress=lambda chunk: in_time_range(
                chunk.message_start_time, chunk.message_end_time
            ),
        )

    def _should_include_wrapper(channel: Channel, schema: Schema | None) -> bool:
        seen_channels.add(channel.id)
        return should_include(channel, schema)

    inner = _inner_prefetch if num_workers > 0 else _inner
    yield from _read_inner(
        inner(),
        _should_include_wrapper,
        exclude_channels,
        start_time_ns,
        end_time_ns,
    )


def _should_include_all(_channel: Channel, _schema: Schema | None) -> bool:
    return True


def include_topics(topics: str | Iterable[str]) -> Callable[[Channel, Schema | None], bool]:
    """Create a filter function that accepts only channels matching the given topic(s).

    Intended for use as the ``should_include`` argument to :func:`read_message`.

    Args:
        topics: A single topic string or an iterable of topic strings to include.

    Returns:
        A callable ``(Channel, Schema | None) -> bool`` that returns True for matching channels.
    """
    topic_set = {topics} if isinstance(topics, str) else set(topics)
    return lambda channel, _schema: channel.topic in topic_set


def read_message(
    stream: IO[bytes] | Iterable[IO[bytes] | Iterable[_MessageTuple]],
    should_include: _ShouldIncludeType = _should_include_all,
    start_time_ns: int = 0,
    end_time_ns: int = sys.maxsize,
    validate_crc: bool = False,
    reverse: bool = False,
    num_workers: int = 0,
) -> _ReaderReturnType:
    """Read messages from MCAP stream(s).

    Args:
        stream: Single IO[bytes] stream or iterable of streams/generators
        should_include: Filter function for channels
        start_time_ns: Start time (inclusive) in nanoseconds
        end_time_ns: End time (exclusive) in nanoseconds
        validate_crc: Whether to validate CRC checksums
        reverse: If True, yield messages in descending log_time order.
                Only supported for seekable streams.
        num_workers: Number of worker threads for parallel chunk decompression.
                When > 0, uses a ThreadPoolExecutor to decompress chunks ahead
                in parallel (zstd/lz4 release the GIL). For seekable streams,
                only effective with non-overlapping chunks.

    Returns:
        Generator of (schema, channel, message) tuples

    Raises:
        McapError: If reverse=True on a non-seekable stream
    """
    if isinstance(stream, io.IOBase):
        io_stream = cast("IO[bytes]", stream)
        if stream.seekable():
            return _read_message_seeking(
                io_stream,
                should_include,
                start_time_ns,
                end_time_ns,
                validate_crc,
                reverse,
                num_workers,
            )
        return _read_message_non_seeking(
            io_stream,
            should_include,
            start_time_ns,
            end_time_ns,
            validate_crc,
            reverse,
            num_workers,
        )

    if isinstance(stream, Iterable):
        streams = cast("Iterable[IO[bytes] | Iterable[_MessageTuple]]", stream)
        remapper = Remapper()

        def remap_schema_channel(
            generator: Iterable[_MessageTuple],
            stream_id: int,
        ) -> _ReaderReturnType:
            for schema, channel, message in generator:
                mapped_schema = remapper.remap_schema(stream_id, schema)
                mapped_channel = remapper.remap_channel(stream_id, channel)
                mapped_message = remapper.remap_message(stream_id, message)
                yield (
                    mapped_schema,
                    mapped_channel,
                    mapped_message,
                )

        return heapq.merge(
            *(
                remap_schema_channel(
                    read_message(
                        cast("IO[bytes]", s),
                        should_include,
                        start_time_ns,
                        end_time_ns,
                        validate_crc,
                        reverse,
                        num_workers,
                    )
                    if isinstance(s, io.IOBase)
                    else cast("Iterable[_MessageTuple]", s),
                    stream_id=i,
                )
                for i, s in enumerate(streams)
            ),
            key=lambda x: x[2].log_time,
            reverse=reverse,
        )
    raise TypeError(f"Unsupported stream type: {type(stream)}")


class _SchemaProtocol(Protocol):
    id: int
    name: str
    encoding: str
    data: bytes


_DecoderFn = Callable[[bytes | memoryview], Any]


class DecoderFactoryProtocol(Protocol):
    def decoder_for(
        self, message_encoding: str, schema: _SchemaProtocol | None
    ) -> _DecoderFn | None: ...


class ChannelDecoderFactoryProtocol(Protocol):
    """Decoder factory that receives channel info, enabling per-channel decoder instances.

    Useful for stateful decoders (e.g. H.264 video) that need independent state per topic.
    Implementations must set ``channel_aware = True`` as a class attribute so that
    ``read_message_decoded`` passes the channel and caches per (schema, channel).
    """

    channel_aware: bool

    def decoder_for(
        self,
        message_encoding: str,
        schema: _SchemaProtocol | None,
        channel: Channel,
    ) -> _DecoderFn | None: ...


@dataclass(frozen=True)
class DecodedMessage:
    schema: Schema | None
    channel: Channel
    message: Message
    decoder_function: Callable[[Schema | None, Channel, Message], Any]

    @cached_property
    def decoded_message(self) -> Any:
        return self.decoder_function(self.schema, self.channel, self.message)


def read_message_decoded(
    stream: IO[bytes] | Iterable[IO[bytes] | Iterable[_MessageTuple]],
    should_include: _ShouldIncludeType = _should_include_all,
    start_time_ns: int = 0,
    end_time_ns: int = sys.maxsize,
    decoder_factories: Iterable[DecoderFactoryProtocol | ChannelDecoderFactoryProtocol] = (),
    reverse: bool = False,
    validate_crc: bool = False,
    num_workers: int = 0,
) -> Generator[DecodedMessage, None, None]:
    decoders: dict[tuple[int, int], _DecoderFn] = {}

    # Split factories once so we can dispatch without per-message getattr.
    # `channel_aware` is the discriminator on the public Protocol union;
    # getattr keeps the class attribute optional on plain DecoderFactoryProtocol.
    channel_factories: list[ChannelDecoderFactoryProtocol] = []
    schema_factories: list[DecoderFactoryProtocol] = []
    for f in decoder_factories:
        if getattr(f, "channel_aware", False):
            channel_factories.append(f)  # ty: ignore[invalid-argument-type]
        else:
            schema_factories.append(f)  # ty: ignore[invalid-argument-type]

    def _resolve(
        message_encoding: str, schema: Schema | None, channel: Channel
    ) -> _DecoderFn | None:
        for factory in channel_factories:
            if decoder := factory.decoder_for(message_encoding, schema, channel):
                return decoder
        for factory in schema_factories:
            if decoder := factory.decoder_for(message_encoding, schema):
                return decoder
        return None

    def decoded_message(schema: Schema | None, channel: Channel, message: Message) -> Any:
        cache_key = (schema.id if schema else 0, channel.id)

        if decoder := decoders.get(cache_key):
            return decoder(message.data)

        decoder = _resolve(channel.message_encoding, schema, channel)
        if decoder:
            decoders[cache_key] = decoder
            return decoder(message.data)

        # No decoder found - return raw data for schemaless, raise for schema-based
        if schema is None:
            return message.data

        raise ValueError(
            f"no decoder factory supplied for message encoding {channel.message_encoding}, "
            f"schema {schema}"
        )

    for schema, channel, message in read_message(
        stream,
        should_include,
        start_time_ns,
        end_time_ns,
        validate_crc=validate_crc,
        reverse=reverse,
        num_workers=num_workers,
    ):
        yield DecodedMessage(schema, channel, message, decoded_message)
