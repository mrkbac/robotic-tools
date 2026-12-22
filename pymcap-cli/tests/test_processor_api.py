from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO

import pytest
from pymcap_cli.core.input_options import InputOptions
from pymcap_cli.core.mcap_processor import (
    InputFile,
    McapProcessor,
    OutputOptions,
    ProcessingOptions,
)
from pymcap_cli.core.processors.base import (
    ChunkContext,
    ChunkDecision,
    InputProcessor,
    MessageScope,
)
from pymcap_cli.core.processors.topic_rewrite import TopicRewriteProcessor
from small_mcap import CompressionType, McapWriter, get_summary, read_message

from tests.helpers import chunk_context, lazy_chunk


@dataclass(frozen=True)
class _StubMessageIndex:
    channel_id: int


class _NotAProcessor:
    pass


class _NoMessageProcessor(InputProcessor):
    def message_scope(self, context: ChunkContext) -> MessageScope:
        _ = context
        return MessageScope.none()


class _ChannelScopedProcessor(InputProcessor):
    def message_scope(self, context: ChunkContext) -> MessageScope:
        _ = context
        return MessageScope.channels({1})


def _processing_options(
    *,
    input_options: InputOptions | None = None,
    output_options: OutputOptions | None = None,
) -> ProcessingOptions:
    return ProcessingOptions(
        inputs=[
            InputFile(
                stream=BytesIO(b""),
                size=0,
                options=input_options or InputOptions.from_args(),
            )
        ],
        input_options=InputOptions.from_args(),
        output_options=output_options or OutputOptions(),
    )


def test_input_processor_role_is_validated_before_processing() -> None:
    input_options = InputOptions.from_args(extra_processors=[_NotAProcessor()])  # type: ignore[list-item]

    with pytest.raises(TypeError, match="InputProcessor"):
        McapProcessor(_processing_options(input_options=input_options))


def test_output_router_role_is_validated_before_processing() -> None:
    output_options = OutputOptions(routers=[_NotAProcessor()])  # type: ignore[list-item]

    with pytest.raises(TypeError, match="OutputRouter"):
        McapProcessor(_processing_options(output_options=output_options))


def test_default_message_scope_decodes_for_correctness() -> None:
    proc = InputProcessor()

    assert proc.on_chunk(chunk_context(), lazy_chunk(0, 1)) is ChunkDecision.DECODE


def test_none_message_scope_fast_copies_without_indexes() -> None:
    proc = _NoMessageProcessor()

    assert proc.on_chunk(chunk_context(), lazy_chunk(0, 1)) is ChunkDecision.CONTINUE


def test_channel_message_scope_decodes_when_indexes_are_missing() -> None:
    proc = _ChannelScopedProcessor()

    assert proc.on_chunk(chunk_context(), lazy_chunk(0, 1)) is ChunkDecision.DECODE


def test_channel_message_scope_fast_copies_unmatched_indexes() -> None:
    proc = _ChannelScopedProcessor()

    assert (
        proc.on_chunk(chunk_context([_StubMessageIndex(channel_id=2)]), lazy_chunk(0, 1))
        is ChunkDecision.CONTINUE
    )


def test_channel_message_scope_decodes_matching_indexes() -> None:
    proc = _ChannelScopedProcessor()

    assert (
        proc.on_chunk(chunk_context([_StubMessageIndex(channel_id=1)]), lazy_chunk(0, 1))
        is ChunkDecision.DECODE
    )


def _build_mcap(
    topics: list[tuple[int, str, list[tuple[int, bytes]]]], *, use_chunking: bool = True
) -> bytes:
    buf = BytesIO()
    writer = McapWriter(buf, use_chunking=use_chunking, compression=CompressionType.NONE)
    writer.start()
    writer.add_schema(1, "std_msgs/msg/String", "ros2msg", b"string data\n")
    for ch_id, topic, _msgs in topics:
        writer.add_channel(ch_id, topic, "cdr", 1)
    for ch_id, _topic, msgs in topics:
        for log_time, data in msgs:
            writer.add_message(ch_id, log_time=log_time, data=data, publish_time=log_time)
    writer.finish()
    return buf.getvalue()


def test_merge_restores_channel_excluded_by_earlier_stream(tmp_path) -> None:
    g0 = _build_mcap([(1, "/lidar_top", [(100, b"a")])])
    g1 = _build_mcap([(1, "/lidar_top", [(200, b"b")])])
    out_path = tmp_path / "merged.mcap"

    proc = McapProcessor(
        ProcessingOptions(
            inputs=[
                InputFile(
                    BytesIO(g0),
                    len(g0),
                    InputOptions.from_args(exclude_topic_regex=[r"^/lidar_top$"]),
                ),
                InputFile(BytesIO(g1), len(g1), InputOptions.from_args()),
            ],
            input_options=InputOptions.from_args(),
            output_options=OutputOptions(compression="none"),
        )
    )
    with out_path.open("wb") as out:
        proc.process(out)
    with out_path.open("rb") as f:
        msgs = [(ch.topic, msg.log_time) for _s, ch, msg in read_message(f)]
    assert msgs == [("/lidar_top", 200)]


def test_merge_swapped_channel_ids_do_not_poison_filter_cache(tmp_path) -> None:
    f0 = _build_mcap([(1, "/cam_front", [(100, b"a0")]), (2, "/lidar_top", [(100, b"b0")])])
    f1 = _build_mcap([(1, "/lidar_top", [(200, b"b1")]), (2, "/cam_front", [(200, b"a1")])])
    out_path = tmp_path / "merged.mcap"

    proc = McapProcessor(
        ProcessingOptions(
            inputs=[
                InputFile(BytesIO(f0), len(f0), InputOptions.from_args()),
                InputFile(
                    BytesIO(f1),
                    len(f1),
                    InputOptions.from_args(include_topic_regex=[r"^/cam_front$"]),
                ),
            ],
            input_options=InputOptions.from_args(),
            output_options=OutputOptions(compression="none"),
        )
    )
    with out_path.open("wb") as out:
        proc.process(out)
    with out_path.open("rb") as f:
        msgs = [(ch.topic, msg.log_time) for _s, ch, msg in read_message(f)]
    assert msgs == [("/cam_front", 100), ("/lidar_top", 100), ("/cam_front", 200)]


def test_use_chunking_false_decodes_chunked_input_into_unchunked_output(tmp_path) -> None:
    src = _build_mcap([(1, "/lidar_top", [(100, b"a")])])
    out_path = tmp_path / "unchunked.mcap"
    proc = McapProcessor(
        ProcessingOptions(
            inputs=[InputFile(BytesIO(src), len(src), InputOptions.from_args())],
            input_options=InputOptions.from_args(),
            output_options=OutputOptions(compression="none", use_chunking=False),
        )
    )
    with out_path.open("wb") as out:
        proc.process(out)
    with out_path.open("rb") as f:
        summary = get_summary(f)
    assert summary is not None
    assert summary.statistics is not None
    assert summary.statistics.chunk_count == 0


def _merge(sources: list[bytes], options: list[InputOptions], out_path) -> list[tuple[str, int]]:
    proc = McapProcessor(
        ProcessingOptions(
            inputs=[
                InputFile(BytesIO(data), len(data), opts)
                for data, opts in zip(sources, options, strict=True)
            ],
            input_options=InputOptions.from_args(),
            output_options=OutputOptions(compression="none"),
        )
    )
    with out_path.open("wb") as out:
        proc.process(out)
    with out_path.open("rb") as f:
        return [(ch.topic, msg.log_time) for _s, ch, msg in read_message(f)]


@pytest.mark.parametrize("use_chunking", [True, False])
def test_merge_keeps_messages_when_same_topic_has_different_channel_ids(
    use_chunking: bool, tmp_path
) -> None:
    sources = [
        _build_mcap([(1, "/lidar_top", [(100, b"a")])], use_chunking=use_chunking),
        _build_mcap([(9, "/lidar_top", [(200, b"b")])], use_chunking=use_chunking),
    ]
    # Excluding metadata and attachments enables the pre-scan that skips whole chunks.
    options = [
        InputOptions.from_args(
            include_topic_regex=[r"^/lidar_top$"], include_metadata=False, include_attachments=False
        )
        for _ in sources
    ]
    assert _merge(sources, options, tmp_path / "out.mcap") == [
        ("/lidar_top", 100),
        ("/lidar_top", 200),
    ]


def test_merge_applies_topic_filter_before_rename_for_every_stream(tmp_path) -> None:
    rename = TopicRewriteProcessor({r"^/": "/robot1/"})
    sources = [_build_mcap([(1, "/cam_front", [(t, b"x")])]) for t in (100, 200)]
    options = [
        InputOptions.from_args(include_topic_regex=[r"^/cam_front$"], extra_processors=[rename])
        for _ in sources
    ]
    expected = [("/robot1/cam_front", 100), ("/robot1/cam_front", 200)]
    assert _merge(sources, options, tmp_path / "out.mcap") == expected
    # A processor instance reused for a second run must rewrite again.
    assert _merge(sources, options, tmp_path / "again.mcap") == expected


def test_merge_renames_channel_first_included_by_later_stream(tmp_path) -> None:
    rename = TopicRewriteProcessor({r"^/": "/robot1/"})
    sources = [_build_mcap([(1, "/cam_front", [(t, b"x")])]) for t in (100, 200)]
    options = [
        InputOptions.from_args(exclude_topic_regex=[r"^/cam_front$"], extra_processors=[rename]),
        InputOptions.from_args(extra_processors=[rename]),
    ]
    assert _merge(sources, options, tmp_path / "out.mcap") == [("/robot1/cam_front", 200)]
