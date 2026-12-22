"""Rebuild MCAP summary section from data section."""

import io
import struct
from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import IO

from small_mcap.exceptions import EndOfFileError, McapError
from small_mcap.reader import (
    _FOOTER_SIZE,
    _RECORD_HEADER_SIZE,
    MAGIC_SIZE,
    _breakup_chunk_definitions,
    _get_chunk_data_stream,
    breakup_chunk,
    get_header,
    get_summary,
    stream_reader,
)
from small_mcap.records import (
    OPCODE_AND_LEN_STRUCT,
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
)

# opcode + length + channel_id + sequence + log_time + publish_time
MESSAGE_RECORD_OVERHEAD = 1 + 8 + 2 + 4 + 8 + 8


def _estimate_size_from_indexes(indexes: list[MessageIndex], chunk_size: int) -> dict[int, int]:
    """Estimate message sizes from MessageIndex offsets without decompressing.

    This calculates approximate message sizes by looking at the gaps between message
    offsets within a chunk. The size is estimated as the difference between consecutive
    offsets minus the message record header size.

    Args:
        indexes: List of MessageIndex records for a chunk
        chunk_size: Uncompressed size of the chunk

    Returns:
        Dict mapping channel_id to total estimated bytes for that channel
    """

    # Fast path: single channel (common case)
    if len(indexes) == 1:
        idx = indexes[0]
        offsets = idx.offsets
        if not offsets:
            return {}
        total = sum(
            offsets[i + 1] - offsets[i] - MESSAGE_RECORD_OVERHEAD for i in range(len(offsets) - 1)
        )
        total += chunk_size - offsets[-1] - MESSAGE_RECORD_OVERHEAD  # last message
        return {idx.channel_id: total}

    # Multi-channel: collect all (offset, channel_id) pairs and sort by offset
    # Pre-calculate total size to avoid list resizing
    total_records = sum(len(idx.timestamps) for idx in indexes)
    all_msgs: list[tuple[int, int]] = [(0, 0)] * total_records

    i = 0
    for idx in indexes:
        ch = idx.channel_id
        for offset in idx.offsets:
            all_msgs[i] = (offset, ch)
            i += 1

    all_msgs.sort()  # Sort by offset (first element)

    if not all_msgs:
        return {}

    # Calculate sizes in a single pass
    sizes: dict[int, int] = {}
    for j in range(len(all_msgs) - 1):
        offset, ch = all_msgs[j]
        next_offset = all_msgs[j + 1][0]
        sizes[ch] = sizes.get(ch, 0) + (next_offset - offset - MESSAGE_RECORD_OVERHEAD)

    # Last message extends to chunk_size
    offset, ch = all_msgs[-1]
    sizes[ch] = sizes.get(ch, 0) + (chunk_size - offset - MESSAGE_RECORD_OVERHEAD)

    return sizes


@dataclass(slots=True)
class RebuildInfo:
    """Result of rebuilding MCAP summary from data section.

    Attributes:
        header: The MCAP file header
        summary: The rebuilt summary section
        channel_sizes: Optional dict mapping channel_id to total uncompressed message data bytes.
            This represents the sum of len(message.data) for all messages on each channel.
            None if calculate_channel_sizes was False.
        estimated_channel_sizes: Whether channel_sizes are estimated (True) or exact (False).
            Only meaningful when channel_sizes is not None.
        chunk_information: Optional dict mapping chunk offset to MessageIndex records.
        next_offset: Byte offset where the next read should start.
    """

    header: Header
    summary: Summary
    channel_sizes: dict[int, int] | None = None
    estimated_channel_sizes: bool = False
    chunk_information: dict[int, list[MessageIndex]] | None = None
    next_offset: int = 0


def read_info_approximate(
    stream: IO[bytes],
    progress_callback: Callable[[int, int], None] | None = None,
) -> RebuildInfo | None:
    """Read MCAP summary plus per-chunk MessageIndex records by random-access seek.

    Unlike :func:`rebuild_summary`, this never scans the data section — only the
    summary block and the small MessageIndex records pointed to by each
    ``ChunkIndex.message_index_offsets``. On a multi-GB file this is orders of
    magnitude faster, at the cost of approximate per-channel sizes (computed
    from MessageIndex offset deltas, identical to
    ``rebuild_summary(exact_sizes=False)``).

    If ``progress_callback`` is provided, it is invoked as
    ``progress_callback(read_message_indexes, message_index_count)`` once before
    any indexes are read and again after each MessageIndex record.

    Returns ``None`` if the file has no summary section.
    """
    if not stream.seekable():
        return None
    header = get_header(stream)
    summary = get_summary(stream)
    if summary is None:
        return None

    # Read Footer.summary_start so next_offset points at the start of the summary section
    # rather than defaulting to 0.
    next_offset = 0
    try:
        stream.seek(-(_FOOTER_SIZE + MAGIC_SIZE), io.SEEK_END)
        footer = next(iter(stream_reader(stream, skip_magic=True)))
        if isinstance(footer, Footer) and footer.summary_start > 0:
            next_offset = footer.summary_start
    except (OSError, StopIteration, EndOfFileError):
        pass

    chunk_information: dict[int, list[MessageIndex]] = {}
    channel_sizes: dict[int, int] = defaultdict(int)
    message_index_count = sum(
        len(chunk_index.message_index_offsets) for chunk_index in summary.chunk_indexes
    )
    read_message_indexes = 0
    if progress_callback is not None:
        progress_callback(read_message_indexes, message_index_count)

    for chunk_index in summary.chunk_indexes:
        offsets_by_channel = chunk_index.message_index_offsets
        if not offsets_by_channel:
            chunk_information[chunk_index.chunk_start_offset] = []
            continue

        sorted_offsets = sorted(offsets_by_channel.values())
        first_offset = sorted_offsets[0]
        stream.seek(first_offset)
        group_blob = stream.read(chunk_index.message_index_length)
        group_buffer = io.BytesIO(group_blob)

        indexes: list[MessageIndex] = []
        for offset in sorted_offsets:
            group_buffer.seek(offset - first_offset)
            indexes.append(MessageIndex.read_record(group_buffer))
            read_message_indexes += 1
            if progress_callback is not None:
                progress_callback(read_message_indexes, message_index_count)
        chunk_information[chunk_index.chunk_start_offset] = indexes

        for channel_id, size in _estimate_size_from_indexes(
            indexes, chunk_index.uncompressed_size
        ).items():
            channel_sizes[channel_id] += size

    return RebuildInfo(
        header=header,
        summary=summary,
        channel_sizes=dict(channel_sizes),
        estimated_channel_sizes=True,
        chunk_information=chunk_information,
        next_offset=next_offset,
    )


def _breakup_chunk_with_offsets(
    chunk: Chunk, validate_crc: bool = False
) -> Iterable[tuple[int, McapRecord]]:
    """Like breakup_chunk but yields (offset, record) tuples.

    The offset is the byte position of the record within the uncompressed chunk data,
    suitable for use in MessageIndex records.
    """
    data = _get_chunk_data_stream(chunk, validate_crc=validate_crc)
    view = memoryview(data)
    pos = 0

    while pos < len(view):
        record_start = pos  # Offset of this record in chunk
        opcode, length = OPCODE_AND_LEN_STRUCT.unpack_from(view, pos)
        pos += _RECORD_HEADER_SIZE
        record_data_end = pos + length
        if record_data_end > len(view):
            raise struct.error("Chunk record length exceeds decompressed chunk data")

        if opcode == Opcode.MESSAGE:
            yield (record_start, Message.read(view[pos:record_data_end]))
        elif opcode == Opcode.CHANNEL:
            yield (record_start, Channel.read(view[pos:record_data_end]))
        elif opcode == Opcode.SCHEMA:
            yield (record_start, Schema.read(view[pos:record_data_end]))

        pos = record_data_end


def _skip_unknown_records(stream: IO[bytes], start: int, opcode: int) -> int:
    """Return the offset of the first ``opcode`` record at or after ``start``.

    ``stream_reader`` silently skips unknown record types, so the end of the previously
    yielded record is not necessarily where the current one begins.
    """
    resume_pos = stream.tell()
    pos = start
    while True:
        stream.seek(pos)
        found, length = OPCODE_AND_LEN_STRUCT.unpack(stream.read(_RECORD_HEADER_SIZE))
        if found == opcode:
            break
        pos += _RECORD_HEADER_SIZE + length
    stream.seek(resume_pos)
    return pos


def rebuild_summary(
    stream: IO[bytes],
    *,
    validate_crc: bool,
    calculate_channel_sizes: bool,
    exact_sizes: bool,
    initial_state: RebuildInfo | None = None,
    skip_magic: bool = False,
    allow_incomplete_tail_only: bool = False,
) -> RebuildInfo:
    """Rebuild summary section from an MCAP file's data section.

    This function reconstructs the summary section by reading through the data section
    and collecting all necessary information. It reuses the same chunk processing logic
    as message reading to efficiently handle channel definitions.

    Args:
        stream: Seekable input stream positioned at the start of the file, or at
            ``initial_state.next_offset`` when resuming.
        validate_crc: Whether to validate CRC checksums when processing chunks
        calculate_channel_sizes: Whether to calculate per-channel message data sizes.
        exact_sizes: When True, decompresses all chunks for exact sizes. When False, estimates
            sizes from MessageIndex offsets (faster but approximate). Only relevant when
            calculate_channel_sizes=True.
        initial_state: Optional previous RebuildInfo to resume from. When used for resuming, first
            seek to initial_state.next_offset before calling and set skip_magic=True.
        allow_incomplete_tail_only: Ignore an incomplete final record, but propagate corruption
            found in any complete record.

    Returns:
        RebuildInfo containing header, summary, and optionally channel_sizes.
        The estimated_channel_sizes flag indicates if sizes are estimated.
        The next_offset field contains the byte position where reading stopped.

    Raises:
        McapError: If the file is invalid or header is missing
    """
    stream_end: int | None = None
    if allow_incomplete_tail_only and stream.seekable():
        initial_position = stream.tell()
        stream.seek(0, io.SEEK_END)
        stream_end = stream.tell()
        stream.seek(initial_position)

    # Initialize or resume from previous state
    if initial_state is not None:
        # Resume from previous state
        header = initial_state.header
        previous_summary = initial_state.summary
        previous_statistics = previous_summary.statistics
        assert previous_statistics is not None, "Initial state's summary must have statistics"
        statistics = Statistics(
            message_count=previous_statistics.message_count,
            schema_count=previous_statistics.schema_count,
            channel_count=previous_statistics.channel_count,
            attachment_count=previous_statistics.attachment_count,
            metadata_count=previous_statistics.metadata_count,
            chunk_count=previous_statistics.chunk_count,
            message_start_time=previous_statistics.message_start_time,
            message_end_time=previous_statistics.message_end_time,
            channel_message_counts=defaultdict(int, previous_statistics.channel_message_counts),
        )
        summary = Summary(
            statistics=statistics,
            schemas=dict(previous_summary.schemas),
            channels=dict(previous_summary.channels),
            chunk_indexes=list(previous_summary.chunk_indexes),
            attachment_indexes=list(previous_summary.attachment_indexes),
            metadata_indexes=list(previous_summary.metadata_indexes),
        )
        channel_sizes = defaultdict(int, initial_state.channel_sizes or {})
        chunk_information = {
            offset: list(indexes)
            for offset, indexes in (initial_state.chunk_information or {}).items()
        }
    else:
        # Start fresh
        header = None
        summary = Summary()
        statistics = Statistics(
            attachment_count=0,
            channel_count=0,
            channel_message_counts=defaultdict(int),
            chunk_count=0,
            message_count=0,
            message_end_time=0,
            message_start_time=0,
            metadata_count=0,
            schema_count=0,
        )
        channel_sizes = defaultdict(int)
        chunk_information = {}

    # These always start fresh (handle chunk boundaries)
    pending_chunk: LazyChunk | None = None
    pending_chunk_start_offset: int = 0
    pending_indexes: list[MessageIndex] = []
    pending_message_index_offsets: dict[int, int] = {}
    # Chunks counted from their indexes alone. An index names the channels of a chunk's
    # messages, not the definitions it holds, so these may define a later chunk's channels.
    undecoded_chunks: list[LazyChunk] = []
    pending_prior_message_start_time = 0
    pending_prior_message_end_time = 0
    next_offset = stream.tell()

    def update_message(record: Message) -> None:
        # Update message time statistics
        if statistics.message_start_time == 0:
            statistics.message_start_time = record.log_time
        else:
            statistics.message_start_time = min(statistics.message_start_time, record.log_time)
        if statistics.message_end_time == 0:
            statistics.message_end_time = record.log_time
        else:
            statistics.message_end_time = max(statistics.message_end_time, record.log_time)

        # Update channel message count
        statistics.message_count += 1
        statistics.channel_message_counts[record.channel_id] += 1
        # Calculate channel sizes if requested
        if calculate_channel_sizes:
            channel_sizes[record.channel_id] += len(record.data)

    def finish_chunk(*, force: bool = False, rebuild_indexes: bool = False) -> None:
        nonlocal pending_chunk, pending_indexes
        if pending_chunk is None:
            return

        if (
            force
            or exact_sizes
            or not pending_indexes
            or any(msg_idx.channel_id not in summary.channels for msg_idx in pending_indexes)
        ):
            if rebuild_indexes:
                # Rebuild MessageIndex records from chunk data
                rebuilt_indexes: dict[int, MessageIndex] = {}
                for offset, record in _breakup_chunk_with_offsets(
                    pending_chunk.to_chunk(stream),
                    validate_crc=validate_crc,
                ):
                    if isinstance(record, Channel):
                        summary.channels[record.id] = record
                    elif isinstance(record, Schema):
                        summary.schemas[record.id] = record
                    elif isinstance(record, Message):
                        update_message(record)
                        # Build MessageIndex entry
                        if record.channel_id not in rebuilt_indexes:
                            rebuilt_indexes[record.channel_id] = MessageIndex(
                                channel_id=record.channel_id, timestamps=[], offsets=[]
                            )
                        rebuilt_indexes[record.channel_id].timestamps.append(record.log_time)
                        rebuilt_indexes[record.channel_id].offsets.append(offset)
                # Replace pending_indexes with rebuilt ones
                pending_indexes = list(rebuilt_indexes.values())
            else:
                # Original path - no index rebuilding
                for record in breakup_chunk(
                    pending_chunk.to_chunk(stream),
                    validate_crc=validate_crc,
                ):
                    if isinstance(record, Channel):
                        summary.channels[record.id] = record
                    elif isinstance(record, Schema):
                        summary.schemas[record.id] = record
                    elif isinstance(record, Message):
                        update_message(record)
            if undecoded_chunks and any(
                index.channel_id not in summary.channels for index in pending_indexes
            ):
                for chunk in undecoded_chunks:
                    for definition in _breakup_chunk_definitions(
                        chunk.to_chunk(stream), validate_crc=validate_crc
                    ):
                        if isinstance(definition, Channel):
                            summary.channels.setdefault(definition.id, definition)
                        else:
                            summary.schemas.setdefault(definition.id, definition)
                undecoded_chunks.clear()
        else:
            undecoded_chunks.append(pending_chunk)
            if calculate_channel_sizes:
                estimated_sizes = _estimate_size_from_indexes(
                    pending_indexes, pending_chunk.uncompressed_size
                )
                for channel_id, size in estimated_sizes.items():
                    channel_sizes[channel_id] += size

            for idx in pending_indexes:
                statistics.message_count += len(idx.timestamps)
                statistics.channel_message_counts[idx.channel_id] += len(idx.timestamps)

        # Store MessageIndex records for this chunk
        if pending_indexes:
            chunk_information[pending_chunk_start_offset] = pending_indexes.copy()

        pending_indexes.clear()
        pending_message_index_offsets.clear()
        pending_chunk = None

    def discard_pending_chunk() -> None:
        nonlocal next_offset, pending_chunk
        assert pending_chunk is not None
        statistics.chunk_count -= 1
        statistics.message_start_time = pending_prior_message_start_time
        statistics.message_end_time = pending_prior_message_end_time
        next_offset = pending_chunk_start_offset
        pending_indexes.clear()
        pending_message_index_offsets.clear()
        pending_chunk = None

    message_index_start_offset: int = 0
    prev_pos = stream.tell()
    last_message_index_end_offset: int = 0
    scan_ended_incomplete = False
    tail_opcode: int | None = None

    try:
        for record in stream_reader(
            stream,
            skip_magic=skip_magic,
            emit_chunks=True,
            lazy_chunks=True,
            validate_crc=validate_crc,
        ):
            record_start_pos = prev_pos
            current_pos = stream.tell()
            if stream_end is not None and current_pos > stream_end:
                raise EndOfFileError  # noqa: TRY301
            next_offset = current_pos  # Track position after each successful record read
            prev_pos = current_pos

            if not isinstance(record, MessageIndex):
                # Finish previous chunk and add its ChunkIndex
                if pending_chunk is not None:
                    # Calculate message index section length
                    message_index_length = record_start_pos - message_index_start_offset

                    summary.chunk_indexes.append(
                        ChunkIndex(
                            chunk_length=message_index_start_offset - pending_chunk_start_offset,
                            chunk_start_offset=pending_chunk_start_offset,
                            compression=pending_chunk.compression,
                            compressed_size=pending_chunk.data_len,
                            message_end_time=pending_chunk.message_end_time,
                            message_index_length=message_index_length,
                            message_index_offsets=pending_message_index_offsets.copy(),
                            message_start_time=pending_chunk.message_start_time,
                            uncompressed_size=pending_chunk.uncompressed_size,
                        )
                    )
                finish_chunk()

            if isinstance(record, Header):
                header = record
            elif isinstance(record, Channel):
                summary.channels[record.id] = record
            elif isinstance(record, Schema):
                summary.schemas[record.id] = record
            elif isinstance(record, Message):
                update_message(record)
            elif isinstance(record, LazyChunk):
                pending_prior_message_start_time = statistics.message_start_time
                pending_prior_message_end_time = statistics.message_end_time
                pending_chunk_start_offset = record.record_start
                message_index_start_offset = current_pos
                last_message_index_end_offset = message_index_start_offset

                statistics.chunk_count += 1

                # Update time statistics from chunk
                if statistics.message_start_time == 0:
                    statistics.message_start_time = record.message_start_time
                else:
                    statistics.message_start_time = min(
                        statistics.message_start_time, record.message_start_time
                    )
                if statistics.message_end_time == 0:
                    statistics.message_end_time = record.message_end_time
                else:
                    statistics.message_end_time = max(
                        statistics.message_end_time, record.message_end_time
                    )
                pending_chunk = record
            elif isinstance(record, MessageIndex):
                if record.timestamps:
                    pending_indexes.append(record)
                    # Track the position of this MessageIndex for this channel
                    pending_message_index_offsets.setdefault(record.channel_id, record_start_pos)
                # Track the end position of MessageIndex records
                last_message_index_end_offset = current_pos
            elif isinstance(record, Attachment):
                statistics.attachment_count += 1
                offset = _skip_unknown_records(stream, record_start_pos, Opcode.ATTACHMENT)
                summary.attachment_indexes.append(
                    AttachmentIndex(
                        offset=offset,
                        length=current_pos - offset,
                        log_time=record.log_time,
                        create_time=record.create_time,
                        data_size=len(record.data),
                        name=record.name,
                        media_type=record.media_type,
                    )
                )
            elif isinstance(record, Metadata):
                statistics.metadata_count += 1
                offset = _skip_unknown_records(stream, record_start_pos, Opcode.METADATA)
                summary.metadata_indexes.append(
                    MetadataIndex(
                        offset=offset,
                        length=current_pos - offset,
                        name=record.name,
                    )
                )
            elif isinstance(record, DataEnd):
                break
    except EndOfFileError:
        scan_ended_incomplete = True
        if stream_end is None and stream.seekable():
            failed_position = stream.tell()
            stream.seek(0, io.SEEK_END)
            stream_end = stream.tell()
            stream.seek(failed_position)
        if stream_end is not None and next_offset < stream_end:
            failed_position = stream.tell()
            stream.seek(next_offset)
            opcode_bytes = stream.read(1)
            stream.seek(failed_position)
            if opcode_bytes:
                tail_opcode = opcode_bytes[0]
        if pending_chunk is not None and tail_opcode == Opcode.MESSAGE_INDEX:
            pending_indexes.clear()
            pending_message_index_offsets.clear()
            last_message_index_end_offset = message_index_start_offset

    pending_chunk_is_provisional = (
        scan_ended_incomplete
        and pending_chunk is not None
        and tail_opcode in (None, Opcode.MESSAGE_INDEX)
    )
    if pending_chunk_is_provisional:
        assert pending_chunk is not None
        # Read the chunk so corruption in a *complete* record propagates in both modes; a short
        # read means the chunk record itself is incomplete.
        chunk_is_complete = True
        try:
            for _record in breakup_chunk(pending_chunk.to_chunk(stream), validate_crc=validate_crc):
                pass
        except EndOfFileError:
            chunk_is_complete = False
        # Strict mode rolls back the whole unterminated group so a later pass re-reads it. Tail-only
        # mode keeps a complete chunk (its indexes were already dropped above) and only rolls back
        # when the chunk itself is truncated, which would otherwise index bytes past end-of-file.
        if not allow_incomplete_tail_only or not chunk_is_complete:
            discard_pending_chunk()

    if pending_chunk is not None:
        message_index_length = last_message_index_end_offset - message_index_start_offset
        summary.chunk_indexes.append(
            ChunkIndex(
                chunk_length=message_index_start_offset - pending_chunk_start_offset,
                chunk_start_offset=pending_chunk_start_offset,
                compression=pending_chunk.compression,
                compressed_size=pending_chunk.data_len,
                message_end_time=pending_chunk.message_end_time,
                message_index_length=max(0, message_index_length),
                message_index_offsets=pending_message_index_offsets.copy(),
                message_start_time=pending_chunk.message_start_time,
                uncompressed_size=pending_chunk.uncompressed_size,
            )
        )
    prior_chunks = summary.chunk_indexes[:-1]
    # Only skip index rebuilding if there are prior chunks and none have indexes
    # (i.e., the file was written without message indexes). With no prior chunks
    # or with any prior chunk having indexes, default to rebuilding.
    should_rebuild_indexes = not prior_chunks or any(
        ci.message_index_length > 0 for ci in prior_chunks
    )
    if allow_incomplete_tail_only:
        finish_chunk()
    else:
        finish_chunk(force=True, rebuild_indexes=should_rebuild_indexes)

    # Finalize statistics
    statistics.schema_count = len(summary.schemas)
    statistics.channel_count = len(summary.channels)
    summary.statistics = statistics

    if header is None:
        raise McapError("No header found in MCAP file")

    return RebuildInfo(
        header=header,
        summary=summary,
        channel_sizes=channel_sizes if calculate_channel_sizes else None,
        estimated_channel_sizes=calculate_channel_sizes and not exact_sizes,
        chunk_information=chunk_information or None,
        next_offset=next_offset,
    )
