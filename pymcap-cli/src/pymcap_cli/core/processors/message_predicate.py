"""Filter decoded messages with topic-qualified MessagePath predicates."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from mcap_ros2_support_fast.decoder import DecoderFactory as Ros2DecoderFactory
from ros_parser import parse_schema_to_definitions
from ros_parser.message_path import (
    Filter,
    MessagePath,
    MessagePathError,
    ValidationError,
)
from small_mcap import JSONDecoderFactory
from typing_extensions import override

from pymcap_cli.core.named_message_path import parse_topic_path
from pymcap_cli.core.processors.base import (
    Action,
    ChannelContext,
    ChunkContext,
    ChunkDecision,
    InputProcessor,
    MessageContext,
    PipelineContext,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from ros_parser.message_path import MessagePathVariables
    from small_mcap import Channel, Chunk, LazyChunk, Message, Schema


def _result_matches(path: MessagePath, result: object) -> bool:
    if path.is_condition:
        return any(v is True for v in result) if isinstance(result, list) else result is True
    if result is None:
        return False
    return not isinstance(result, (list, tuple)) or len(result) > 0


@dataclass(frozen=True, slots=True)
class MessagePredicate:
    source: str
    path: MessagePath


@dataclass(frozen=True, slots=True)
class _MessageReader:
    topic: str
    decode: Callable[[bytes | memoryview], object]
    predicates: tuple[MessagePredicate, ...]


class MessagePredicateProcessor(InputProcessor):
    """Drop messages that match none of their topic's MessagePath predicates.

    Predicates for one topic are ORed. Topics without predicates pass through
    unchanged. Each path must contain a message-local filter or be a condition like
    ``/topic.x > 1``; AND and OR within one predicate use ``&&`` and ``||``.
    """

    def __init__(
        self,
        paths: list[str],
        *,
        variables: MessagePathVariables | None = None,
    ) -> None:
        grouped: dict[str, list[MessagePredicate]] = {}
        for source in paths:
            parsed = parse_topic_path(source)
            if parsed.has_stream:
                raise ValueError(f"--where does not support stream modifiers (@@): {source!r}")
            has_filter = any(isinstance(segment, Filter) for segment in parsed.segments)
            if not has_filter and not parsed.is_condition:
                raise ValueError(
                    f"--where path must contain a predicate filter or be a condition: {source!r}"
                )
            grouped.setdefault(parsed.topic, []).append(MessagePredicate(source, parsed))
        self.paths_by_topic = {topic: tuple(predicates) for topic, predicates in grouped.items()}
        self.variables = dict(variables or {})
        self._factories = (JSONDecoderFactory(), Ros2DecoderFactory())
        # Chunks have the channel ids of their input, messages those of the output. In a merge
        # one id can be another channel on each side.
        self._target_channels: dict[int, set[int]] = {}
        self._known_channels: dict[int, set[int]] = {}
        self._readers: dict[tuple[int, int], _MessageReader] = {}
        self._registered_topics: set[str] = set()
        # A validated path belongs to its schema, which tells what functions of an empty list take
        self._validated: dict[tuple[str, str, str, bytes], tuple[MessagePredicate, ...]] = {}

    @override
    def initialize(self, context: PipelineContext) -> None:
        for input_context in context.inputs:
            summary = input_context.summary
            if summary is None:
                continue
            for channel in summary.channels.values():
                schema = summary.schemas.get(channel.schema_id) if channel.schema_id else None
                self._register(input_context.stream_id, channel.id, channel, schema)

    @override
    def on_channel(
        self,
        context: ChannelContext,
        channel: Channel,
        schema: Schema | None,
    ) -> Action:
        stream_id = context.input.stream_id
        reader = self._register(stream_id, context.input_channel_id, channel, schema)
        if reader is not None:
            self._readers[(stream_id, channel.id)] = reader
        return Action.CONTINUE

    def _register(
        self, stream_id: int, input_channel_id: int, channel: Channel, schema: Schema | None
    ) -> _MessageReader | None:
        self._known_channels.setdefault(stream_id, set()).add(input_channel_id)
        paths = self.paths_by_topic.get(channel.topic)
        if paths is None:
            return None
        self._registered_topics.add(channel.topic)
        if schema is None:
            raise ValueError(
                f"--where cannot decode topic {channel.topic!r}: channel has no schema"
            )
        decoder = None
        for factory in self._factories:
            decoder = factory.decoder_for(channel.message_encoding, schema)
            if decoder is not None:
                break
        if decoder is None:
            raise ValueError(
                f"--where cannot decode topic {channel.topic!r} with "
                f"{channel.message_encoding!r}/{schema.encoding!r}"
            )
        self._target_channels.setdefault(stream_id, set()).add(input_channel_id)
        key = (channel.topic, schema.name, schema.encoding, bytes(schema.data))
        if key not in self._validated:
            predicates = tuple(
                MessagePredicate(each.source, parse_topic_path(each.source)) for each in paths
            )
            for predicate in predicates:
                self._validate_path(predicate, schema, channel.topic)
            self._validated[key] = predicates
        return _MessageReader(channel.topic, decoder, self._validated[key])

    def _validate_path(
        self,
        predicate: MessagePredicate,
        schema: Schema,
        topic: str,
    ) -> None:
        try:
            definitions = parse_schema_to_definitions(schema.name, schema.data)
        except Exception:  # noqa: BLE001 - JSON schemas have no ROS definition
            return
        root = definitions.get(schema.name)
        if root is None:
            parts = schema.name.split("/")
            root = definitions.get(f"{parts[0]}/{parts[-1]}")
        if root is None:
            return
        try:
            predicate.path.validate(root, definitions)
        except ValidationError as exc:
            raise ValueError(
                f"Invalid --where path {predicate.source!r} for "
                f"topic {topic!r} ({schema.name}): {exc}"
            ) from exc

    @override
    def on_chunk(
        self,
        context: ChunkContext,
        chunk: Chunk | LazyChunk,
    ) -> ChunkDecision:
        del chunk
        indexes = context.message_indexes
        if indexes is None:
            return ChunkDecision.DECODE
        stream_id = context.input.stream_id
        known = self._known_channels.get(stream_id, set())
        targets = self._target_channels.get(stream_id, set())
        if any(index.channel_id not in known or index.channel_id in targets for index in indexes):
            return ChunkDecision.DECODE
        return ChunkDecision.CONTINUE

    @override
    def on_message(self, context: MessageContext, message: Message) -> Iterable[Message]:
        reader = self._readers.get((context.input.stream_id, message.channel_id))
        if reader is None:
            yield message
            return
        decoded = reader.decode(message.data)
        try:
            matched = any(
                _result_matches(predicate.path, predicate.path.apply(decoded, self.variables))
                for predicate in reader.predicates
            )
        except MessagePathError as exc:
            raise MessagePathError(f"--where on {reader.topic!r}: {exc}") from exc
        if matched:
            yield message

    @override
    def finalize(self) -> Iterable[Message]:
        missing = set(self.paths_by_topic) - self._registered_topics
        if missing:
            topics = ", ".join(repr(topic) for topic in sorted(missing))
            raise ValueError(f"--where topic not found: {topics}")
        return ()
