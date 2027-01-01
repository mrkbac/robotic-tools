"""Unified process command — every streaming MCAP→MCAP transform in one pass."""

import logging
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Literal, TypeVar

from cyclopts import Group, Parameter, validators
from rich.console import Console
from ros_parser.message_path import LarkError, MessagePathError

from pymcap_cli.cmd._arg_constraints import (
    constraint_group,
    each_requires,
    requires_one_of,
)
from pymcap_cli.cmd._cli_options import (
    MESSAGE_PATH_GROUP,
    AlwaysDecodeChunkOption,
    AttachmentsModeOption,
    ChunkSizeOption,
    CloudiniVersionOption,
    CompressionLevelOption,
    CompressionOption,
    CompressionWorkersOption,
    DedupIdenticalOption,
    DeleteSourceOption,
    EarlyBailOption,
    EndTimeOption,
    ExcludeTopicOption,
    ForceOverwriteOption,
    IncompressibleSchemaPatternOption,
    LatchFromMetadataOption,
    LatchOption,
    MessagePathVariablesOption,
    MetadataModeOption,
    NoClobberOption,
    OptionalOutputPathOption,
    PointCloudDropInvalidOption,
    PointCloudSortFieldOption,
    SplitAtOption,
    StartTimeOption,
    TopicOption,
    VideoDecodeWorkersOption,
)
from pymcap_cli.cmd._message_filter_options import create_message_filter
from pymcap_cli.cmd._message_path_options import (
    create_message_path_variables,
    output_template_uses_field,
    parse_message_path_scalar,
)
from pymcap_cli.cmd._pointcloud_cleanup import (
    pointcloud_worker_count,
    resolve_pointcloud_cleanup,
)
from pymcap_cli.cmd._rechunk_strategy import RechunkStrategy, build_output_processors
from pymcap_cli.cmd._run_processor import (
    finalize_delete_source,
    resolve_overwrite_policy,
    run_processor,
    run_processor_multi,
)
from pymcap_cli.constants import DEFAULT_CHUNK_SIZE, DEFAULT_COMPRESSION
from pymcap_cli.core.mcap_processor import (
    InputOptions,
    OutputOptions,
)
from pymcap_cli.core.processors.channel_merge import ChannelMergeProcessor
from pymcap_cli.core.processors.dedup import DedupIdenticalProcessor
from pymcap_cli.core.processors.duration_split import DurationSplitProcessor
from pymcap_cli.core.processors.expression_split import ExpressionSplitProcessor
from pymcap_cli.core.processors.message_predicate import MessagePredicateProcessor
from pymcap_cli.core.processors.nth_message import NthMessageProcessor
from pymcap_cli.core.processors.qos_metadata import QosMetadataProcessor
from pymcap_cli.core.processors.size_split import SizeSplitProcessor
from pymcap_cli.core.processors.time_offset import TimeOffsetProcessor
from pymcap_cli.core.processors.timestamp_split import TimestampSplitProcessor
from pymcap_cli.core.processors.topic_alias import TopicAliasProcessor
from pymcap_cli.core.processors.topic_rewrite import TopicRewriteProcessor
from pymcap_cli.core.qos import parse_qos_override_yaml, parse_qos_set_rule
from pymcap_cli.types.duration import duration_ns_token_converter, parse_duration_ns
from pymcap_cli.types.size import parse_size_bytes
from pymcap_cli.utils import (
    AttachmentsMode,
    MetadataMode,
    bytes_to_human,
    compile_topic_patterns,
    parse_time_arg,
)

if TYPE_CHECKING:
    from pymcap_cli.core.processors.base import InputProcessor, OutputRouter

logger = logging.getLogger(__name__)
console = Console()

# Parameter groups (declared once so --help groups every flag consistently)
TOPIC_TRANSFORM_GROUP = Group("Topic Transforms")
TIME_TRANSFORM_GROUP = Group("Time / Decimation")
RECHUNK_GROUP = Group("Rechunking")
COMPRESS_GROUP = Group("Message Compression")
ROS2_COMPATIBILITY_GROUP = Group("ROS 2 Compatibility")
SPLIT_GROUP = Group("Splitting (multi-output)")
SPLIT_EXPR_GROUP = Group("Splitting — Expression Options")
DECODED_FILTER_GROUP = Group("Decoded Message Filtering")

# Split-specific expression knobs only apply under --split-expression.
_EXPRESSION_ONLY_CONSTRAINT = constraint_group(
    each_requires(
        "--split-expression",
        "--split-hysteresis",
        "--split-hysteresis-count",
        "--split-keep-trailing-context",
        "--split-keep-trailing-count",
        "--split-skip-value",
    )
)
_MESSAGE_PATH_VARIABLE_CONSTRAINT = constraint_group(
    requires_one_of("--var", "--where", "--split-expression")
)

T = TypeVar("T")


def _parse_kv_rules(tokens: list[str], value_parser: Callable[[str], T]) -> dict[str, T]:
    """Parse repeatable ``PATTERN=VALUE`` tokens into a mapping.

    Splits on the *first* ``=`` so values may contain further ``=`` characters
    (e.g. regex backreferences in a replacement).
    """
    rules: dict[str, T] = {}
    for tok in tokens:
        if "=" not in tok:
            msg = f"Expected 'PATTERN=VALUE', got {tok!r}"
            raise ValueError(msg)
        pattern, raw = tok.split("=", 1)
        rules[pattern] = value_parser(raw)
    return rules


def _parse_alias_rules(tokens: list[str]) -> dict[str, str | list[str]]:
    """Parse repeatable ``--alias-topic PATTERN=REPLACEMENT`` tokens.

    Multiple tokens with the same pattern fan out — the rule's value becomes
    a list of all replacements supplied for that pattern.
    """
    rules: dict[str, str | list[str]] = {}
    for tok in tokens:
        if "=" not in tok:
            msg = f"Expected 'PATTERN=REPLACEMENT', got {tok!r}"
            raise ValueError(msg)
        pat, repl = tok.split("=", 1)
        existing = rules.get(pat)
        if existing is None:
            rules[pat] = repl
        elif isinstance(existing, list):
            existing.append(repl)
        else:
            rules[pat] = [existing, repl]
    return rules


def process(
    file: list[str],
    output: OptionalOutputPathOption = None,
    *,
    # ----- Recovery -----
    always_decode_chunk: AlwaysDecodeChunkOption = False,
    # ----- Topic filtering -----
    topic: TopicOption = None,
    exclude_topic: ExcludeTopicOption = None,
    # ----- Time filtering -----
    start: StartTimeOption = "",
    end: EndTimeOption = "",
    early_bail: EarlyBailOption = False,
    # ----- Content filtering -----
    metadata_mode: MetadataModeOption = MetadataMode.INCLUDE,
    attachments_mode: AttachmentsModeOption = AttachmentsMode.INCLUDE,
    where: Annotated[
        list[str] | None,
        Parameter(
            name=["--where"],
            group=[DECODED_FILTER_GROUP, _MESSAGE_PATH_VARIABLE_CONSTRAINT],
            help=(
                "Drop messages that match none of the topic-qualified MessagePath "
                "predicates, such as '/topic{x > 1}' or '/topic.x > 1'. Repeatable "
                "predicates for one topic are ORed; use && in the braces or 'and' "
                "outside them for AND. Topics without a predicate pass through."
            ),
        ),
    ] = None,
    # ----- Deduplication -----
    dedup_identical: DedupIdenticalOption = False,
    # ----- Latching -----
    latch: LatchOption = None,
    latch_from_metadata: LatchFromMetadataOption = False,
    # ----- ROS 2 compatibility -----
    qos_format: Annotated[
        Literal["preserve", "numeric"],
        Parameter(
            name=["--qos-format"],
            group=ROS2_COMPATIBILITY_GROUP,
            help=(
                "QoS metadata representation. 'numeric' converts Jazzy string "
                "policy names in offered_qos_profiles to the integer codes "
                "required by Humble."
            ),
        ),
    ] = "preserve",
    qos_override: Annotated[
        Path | None,
        Parameter(
            name=["--qos-override"],
            group=ROS2_COMPATIBILITY_GROUP,
            help=(
                "ROS 2 QoS override YAML. Maps exact topic names to partial "
                "QoS profiles; the values are embedded into every recorded "
                "offered profile for that topic."
            ),
        ),
    ] = None,
    qos_set: Annotated[
        list[str] | None,
        Parameter(
            name=["--qos-set"],
            group=ROS2_COMPATIBILITY_GROUP,
            help=(
                "Set one QoS policy for topics matching a full regex. Format: "
                "'TOPIC_REGEX:POLICY=VALUE'. Repeatable; later matching rules "
                "override earlier rules and --qos-override values."
            ),
        ),
    ] = None,
    # ----- Topic transforms -----
    rename_topic: Annotated[
        list[str] | None,
        Parameter(
            name=["--rename-topic"],
            group=TOPIC_TRANSFORM_GROUP,
            help=(
                "Rewrite Channel.topic via regex substitution. Format: "
                "'PATTERN=REPLACEMENT' (re.sub semantics — backrefs like '\\1' "
                "work). Repeatable; first matching pattern wins."
            ),
        ),
    ] = None,
    alias_topic: Annotated[
        list[str] | None,
        Parameter(
            name=["--alias-topic"],
            group=TOPIC_TRANSFORM_GROUP,
            help=(
                "Emit each matched message under both its original topic and "
                "the replacement. Format: 'PATTERN=REPLACEMENT'. Repeatable; "
                "use the same pattern twice for multi-alias fan-out."
            ),
        ),
    ] = None,
    merge_channels: Annotated[
        bool,
        Parameter(
            name=["--merge-channels"],
            group=TOPIC_TRANSFORM_GROUP,
            help=(
                "Collapse duplicate channels with identical "
                "(topic, schema, encoding, metadata) onto a single channel id "
                "— useful when a recorder restart re-advertised a channel."
            ),
        ),
    ] = False,
    # ----- Time transform / decimation -----
    time_offset: Annotated[
        list[str] | None,
        Parameter(
            name=["--time-offset"],
            group=TIME_TRANSFORM_GROUP,
            help=(
                "Shift log_time / publish_time by an ns offset for matching "
                "channels. Format: 'PATTERN=DURATION' (e.g. '/imu=500ms' or "
                "'/gps=-1s'). Repeatable."
            ),
        ),
    ] = None,
    decimate: Annotated[
        list[str] | None,
        Parameter(
            name=["--decimate"],
            group=TIME_TRANSFORM_GROUP,
            help=(
                "Keep every Nth message on channels whose topic matches. "
                "Format: 'PATTERN=N'. The first message on each channel is "
                "always kept. Repeatable."
            ),
        ),
    ] = None,
    # ----- Message compression (transcode image / point-cloud payloads) -----
    compress_video: Annotated[
        bool,
        Parameter(
            name=["--compress-video"],
            group=COMPRESS_GROUP,
            help=(
                "Transcode Image / CompressedImage topics to CompressedVideo "
                "(H.264/H.265) in the same pass. Composes with topic drop, "
                "rechunk, split, etc."
            ),
        ),
    ] = False,
    compress_pointcloud: Annotated[
        bool,
        Parameter(
            name=["--compress-pointcloud"],
            group=COMPRESS_GROUP,
            help="Transcode PointCloud2 topics to CompressedPointCloud2 (Cloudini).",
        ),
    ] = False,
    video_codec: Annotated[
        str,
        Parameter(name=["--video-codec"], group=COMPRESS_GROUP, help="h264, h265, vp9, or av1."),
    ] = "h264",
    video_quality: Annotated[
        int,
        Parameter(name=["--video-quality"], group=COMPRESS_GROUP, help="CRF (lower=better)."),
    ] = 28,
    video_scale: Annotated[
        int | None,
        Parameter(name=["--video-scale"], group=COMPRESS_GROUP, help="Cap max image dimension."),
    ] = None,
    video_backend: Annotated[
        Literal["auto", "ffmpeg-cli", "gstreamer"],
        Parameter(
            name=["--video-backend"],
            group=COMPRESS_GROUP,
            help="Video encode backend: ffmpeg-cli (system ffmpeg, including its "
            "hardware encoders) or gstreamer (L4T GStreamer nvjpegdec + nvv4l2 — "
            "hardware JPEG decode + encode; nvjpegdec can crush shadows on full-range footage). "
            "auto uses it only when its hardware probe succeeds.",
        ),
    ] = "auto",
    video_encoder: Annotated[
        str | None,
        Parameter(
            name=["--video-encoder"],
            group=COMPRESS_GROUP,
            help="Force a specific encoder (e.g. h264_nvenc, libx264). Auto-detect if unset.",
        ),
    ] = None,
    video_decode_workers: VideoDecodeWorkersOption = None,
    pc_resolution: Annotated[
        float,
        Parameter(
            name=["--pc-resolution"],
            group=COMPRESS_GROUP,
            help="Cloudini lossy point-cloud resolution (m).",
        ),
    ] = 0.01,
    cloudini_version: CloudiniVersionOption = 5,
    pointcloud_drop_invalid: PointCloudDropInvalidOption = None,
    pointcloud_sort_field: PointCloudSortFieldOption = None,
    # ----- Rechunking -----
    rechunk_strategy: Annotated[
        RechunkStrategy,
        Parameter(name=["--rechunk-strategy"], group=RECHUNK_GROUP),
    ] = RechunkStrategy.NONE,
    rechunk_pattern: Annotated[
        list[str] | None,
        Parameter(
            name=["--rechunk-pattern"],
            group=RECHUNK_GROUP,
            help=(
                "Regex matched against Channel.topic (repeatable; only with "
                "--rechunk-strategy=pattern). First match wins across topic "
                "patterns then schema patterns."
            ),
        ),
    ] = None,
    rechunk_schema_pattern: Annotated[
        list[str] | None,
        Parameter(
            name=["--rechunk-schema-pattern"],
            group=RECHUNK_GROUP,
            help=(
                "Regex matched against Schema.name (e.g. "
                "'sensor_msgs/.*Image.*'). Streaming-safe — schema is known "
                "at channel registration time. Evaluated after topic patterns."
            ),
        ),
    ] = None,
    rechunk_max_groups: Annotated[
        int | None,
        Parameter(
            name=["--rechunk-max-groups"],
            group=RECHUNK_GROUP,
            validator=validators.Number(gte=1),
            help=(
                "Hard cap on concurrent chunk groups per output segment. "
                "Overflow channels share the last-created group."
            ),
        ),
    ] = None,
    rechunk_max_memory: Annotated[
        str | None,
        Parameter(
            name=["--rechunk-max-memory"],
            group=RECHUNK_GROUP,
            help=(
                "Cap on total uncompressed bytes buffered across all chunk "
                "groups in a segment (e.g. '256MB'). When exceeded, the "
                "largest in-flight chunk is flushed prematurely."
            ),
        ),
    ] = None,
    incompressible_schema_pattern: IncompressibleSchemaPatternOption = None,
    # ----- Splitting (multi-output) -----
    split_duration: Annotated[
        str | None,
        Parameter(
            name=["--split-duration"],
            group=SPLIT_GROUP,
            help="Split every N time units (e.g. '60s', '1.5m', '1h').",
        ),
    ] = None,
    split_at: SplitAtOption = None,
    split_expression: Annotated[
        str | None,
        Parameter(
            name=["--split-expression"],
            group=[
                SPLIT_GROUP,
                _EXPRESSION_ONLY_CONSTRAINT,
                _MESSAGE_PATH_VARIABLE_CONSTRAINT,
            ],
            help=(
                "Split whenever a ros-parser message path changes value, "
                "e.g. '/gps/fix.status.status'. Extractors must resolve to a primitive; "
                "predicates normalize to true/false."
            ),
        ),
    ] = None,
    var: Annotated[
        MessagePathVariablesOption,
        Parameter(group=[MESSAGE_PATH_GROUP, _MESSAGE_PATH_VARIABLE_CONSTRAINT]),
    ] = None,
    split_max_size: Annotated[
        str | None,
        Parameter(
            name=["--split-max-size"],
            group=SPLIT_GROUP,
            help="Split when accumulated message bytes exceed N (e.g. '1G').",
        ),
    ] = None,
    split_hysteresis: Annotated[
        int | None,
        Parameter(
            name=["--split-hysteresis"],
            group=[SPLIT_EXPR_GROUP, _EXPRESSION_ONLY_CONSTRAINT],
            converter=duration_ns_token_converter,
            validator=validators.Number(gt=0),
            help=(
                "Time hysteresis for --split-expression: a new value must "
                "persist for at least this duration (e.g. '500ms', '2s') "
                "before a segment cut fires."
            ),
        ),
    ] = None,
    split_hysteresis_count: Annotated[
        int | None,
        Parameter(
            name=["--split-hysteresis-count"],
            group=[SPLIT_EXPR_GROUP, _EXPRESSION_ONLY_CONSTRAINT],
            validator=validators.Number(gt=0),
            help=(
                "Count hysteresis for --split-expression: a new value must "
                "appear this many times before a cut fires."
            ),
        ),
    ] = None,
    split_keep_trailing_context: Annotated[
        int | None,
        Parameter(
            name=["--split-keep-trailing-context"],
            group=[SPLIT_EXPR_GROUP, _EXPRESSION_ONLY_CONSTRAINT],
            converter=duration_ns_token_converter,
            validator=validators.Number(gt=0),
            help=(
                "After a transition, also write target-topic messages from "
                "this duration (e.g. '500ms') into the previous segment."
            ),
        ),
    ] = None,
    split_keep_trailing_count: Annotated[
        int | None,
        Parameter(
            name=["--split-keep-trailing-count"],
            group=[SPLIT_EXPR_GROUP, _EXPRESSION_ONLY_CONSTRAINT],
            validator=validators.Number(gt=0),
            help=(
                "After a transition, also write up to this many target-topic "
                "messages into the previous segment."
            ),
        ),
    ] = None,
    split_skip_value: Annotated[
        list[str] | None,
        Parameter(
            name=["--split-skip-value"],
            group=[SPLIT_EXPR_GROUP, _EXPRESSION_ONLY_CONSTRAINT],
            help=(
                "Expression value to omit from split output (repeatable). Values use JSON "
                "scalars when possible; negative values use --split-skip-value=-1."
            ),
        ),
    ] = None,
    output_template: Annotated[
        str,
        Parameter(
            name=["--output-template"],
            group=SPLIT_GROUP,
            help=(
                "Output file naming template, used in split mode. "
                "Variables: {index}, {index1}, {key}, {value}, {start_time}, "
                "{start_time_iso}, {end_time}. Standard Python format specs apply, "
                "e.g. '{value:+d}' and '{index:03d}'."
            ),
        ),
    ] = "output_{index:03d}.mcap",
    # ----- Output -----
    chunk_size: ChunkSizeOption = DEFAULT_CHUNK_SIZE,
    compression: CompressionOption = DEFAULT_COMPRESSION,
    compression_workers: CompressionWorkersOption = None,
    zstd_level: CompressionLevelOption = None,
    force: ForceOverwriteOption = False,
    no_clobber: NoClobberOption = False,
    delete_source: DeleteSourceOption = False,
) -> int:
    """Process MCAP files — recovery, filtering, transforms, splitting in one pass.

    Single command for every streaming MCAP→MCAP operation: recovery of
    corrupt files, topic/time filtering, dedup, latching replay, rename /
    alias / channel-merge, time-offset, decimation, rechunking, and
    multi-output splitting. Multiple input files are merged chronologically.

    Parameters
    ----------
    file
        Path(s) to MCAP file(s) to process (local files or HTTP/HTTPS URLs,
        merged if multiple).
    output
        Output filename. Required unless a --split-* flag is set.
    always_decode_chunk
        Always decode chunks, never use fast copying.
    topic
        Include a topic regex using full-match semantics (repeatable).
    exclude_topic
        Exclude a topic regex using full-match semantics (repeatable).
    start
        Include messages at or after this time (nanoseconds or RFC3339 date).
    end
        Include messages before this time (nanoseconds or RFC3339 date).
    metadata_mode
        Metadata handling: include or exclude metadata records.
    attachments_mode
        Attachments handling: include or exclude attachment records.
    qos_format
        Preserve QoS metadata as recorded, or convert policy names to the
        numeric representation required by ROS 2 Humble.
    qos_override
        Standard ROS 2 topic-to-QoS-profile override YAML to embed.
    qos_set
        Repeatable TOPIC_REGEX:POLICY=VALUE overrides.
    chunk_size
        Chunk size of output file in bytes.
    compression
        Compression algorithm for output file.
    zstd_level
        zstd compression level. Unset by default so unchanged chunks are
        fast-copied as-is; setting it (e.g. 1) forces a full decode/recompress
        of every chunk. Camera/lidar payloads are largely incompressible, so
        higher levels cost a lot of time for little size gain.
    force
        Force overwrite of output file without confirmation.
    no_clobber
        Fail instead of prompting if the output already exists.
    delete_source
        Delete source file(s) after the output is validated.

    Examples
    --------
    ```
    # Recover + change compression in one pass
    pymcap-cli process corrupt.mcap -o fixed.mcap --compression lz4

    # Filter by topic and time
    pymcap-cli process in.mcap -o out.mcap -t '/camera/.*' --start @10s

    # Filter decoded messages; repeated predicates for a topic are ORed
    pymcap-cli process in.mcap -o out.mcap \
        --where '/detections.objects[:]{confidence >= 0.8 && label == "car"}'

    # Merge multiple files with dedup
    pymcap-cli process a.mcap b.mcap -o merged.mcap --dedup-identical

    # Make Jazzy QoS metadata readable by Humble
    pymcap-cli process jazzy.mcap -o humble.mcap --qos-format numeric

    # Correct camera reliability and embed it as Humble-compatible metadata
    pymcap-cli process in.mcap -o fixed.mcap \
        --qos-set '/camera/.*:reliability=best_effort' --qos-format numeric

    # Rename topics and decimate
    pymcap-cli process in.mcap -o out.mcap \\
        --rename-topic '/old/(.*)=/new/\\1' --decimate '/imu/data=10'

    # Split into 60-second segments
    pymcap-cli process in.mcap --split-duration 60s \\
        --output-template 'seg_{index:03d}.mcap'
    ```
    """
    overwrite_policy = resolve_overwrite_policy(force=force, no_clobber=no_clobber)

    # --- Validate output / split mode coupling ---------------------------------
    any_split = bool(split_duration or split_at or split_expression or split_max_size)

    try:
        template_uses_value = output_template_uses_field(output_template, "value")
    except ValueError:
        logger.exception(f"Invalid output template {output_template!r}")
        return 1

    if template_uses_value and not split_expression:
        logger.error("{value} in --output-template requires --split-expression.")
        return 1

    if any_split and output is not None:
        logger.error(
            "--output is for single-file mode; in split mode use --output-template instead."
        )
        return 1
    if not any_split and output is None:
        logger.error("--output is required unless a --split-* flag is set.")
        return 1

    # --- Rechunking validation -------------------------------------------------
    if rechunk_strategy == RechunkStrategy.PATTERN and not (
        rechunk_pattern or rechunk_schema_pattern
    ):
        logger.error(
            "--rechunk-strategy=pattern requires at least one "
            "--rechunk-pattern or --rechunk-schema-pattern."
        )
        return 1
    if rechunk_strategy != RechunkStrategy.PATTERN and (rechunk_pattern or rechunk_schema_pattern):
        logger.error(
            "--rechunk-pattern and --rechunk-schema-pattern require --rechunk-strategy=pattern."
        )
        return 1

    rechunk_max_memory_bytes: int | None = None
    if rechunk_max_memory is not None:
        try:
            rechunk_max_memory_bytes = parse_size_bytes(rechunk_max_memory)
        except ValueError:
            logger.exception(f"Error parsing --rechunk-max-memory {rechunk_max_memory!r}")
            return 1
        if rechunk_max_memory_bytes < 1:
            logger.error("--rechunk-max-memory must be >= 1 byte.")
            return 1

    rechunk_patterns_compiled = []
    rechunk_schema_patterns_compiled = []
    incompressible_patterns_compiled = []
    try:
        if rechunk_pattern:
            rechunk_patterns_compiled = compile_topic_patterns(rechunk_pattern)
        if rechunk_schema_pattern:
            rechunk_schema_patterns_compiled = compile_topic_patterns(rechunk_schema_pattern)
        if incompressible_schema_pattern:
            incompressible_patterns_compiled = compile_topic_patterns(incompressible_schema_pattern)
    except ValueError as e:
        logger.error(str(e))  # noqa: TRY400
        return 1

    # --- Build rule maps -------------------------------------------------------
    try:
        rename_rules = _parse_kv_rules(rename_topic or [], str)
        time_offset_rules = _parse_kv_rules(time_offset or [], parse_duration_ns)
        decimate_rules = _parse_kv_rules(decimate or [], int)
        alias_rules = _parse_alias_rules(alias_topic or [])
        qos_topic_overrides = (
            parse_qos_override_yaml(qos_override.read_text()) if qos_override is not None else {}
        )
        qos_set_rules = [parse_qos_set_rule(token) for token in qos_set or []]
        variables = create_message_path_variables(var)
        where_processor = MessagePredicateProcessor(where, variables=variables) if where else None
        qos_processor = (
            QosMetadataProcessor(
                qos_format=qos_format,
                topic_overrides=qos_topic_overrides,
                set_rules=qos_set_rules,
            )
            if qos_format == "numeric" or qos_topic_overrides or qos_set_rules
            else None
        )
    except (LarkError, MessagePathError, OSError, UnicodeError, TypeError, ValueError) as e:
        logger.error(str(e))  # noqa: TRY400
        return 1

    # --- Build the input processor chain --------------------------------------
    # Order follows core/processors/ARCHITECTURE.md §"Chain ordering":
    # QoS metadata normalization precedes channel merge; alias comes before
    # id-mutators; rewrite is LAST among id-mutators (it produces DECODE_VERIFY
    # decisions); dedup needs every per-message run so it goes after id-mutators
    # that fan out / merge.
    extras: list[InputProcessor] = []
    if qos_processor is not None:
        extras.append(qos_processor)
    if where_processor is not None:
        extras.append(where_processor)
    if alias_rules:
        extras.append(TopicAliasProcessor(alias_rules))
    if merge_channels:
        extras.append(ChannelMergeProcessor())
    if time_offset_rules:
        extras.append(TimeOffsetProcessor(time_offset_rules))
    if decimate_rules:
        extras.append(NthMessageProcessor(decimate_rules))
    if dedup_identical:
        extras.append(DedupIdenticalProcessor())
    if rename_rules:
        extras.append(TopicRewriteProcessor(rename_rules))

    try:
        pointcloud_cleanup = resolve_pointcloud_cleanup(
            pointcloud_compression_enabled=compress_pointcloud,
            pointcloud_drop_invalid=pointcloud_drop_invalid,
            pointcloud_sort_field=pointcloud_sort_field,
        )
    except ValueError as e:
        logger.error(str(e))  # noqa: TRY400
        return 1

    # Payload transcodes run last among input processors: they consume matched
    # image / point-cloud channels and emit on new (compressed-schema) channels,
    # so upstream relabel/alias/dedup see the original messages first. Imported
    # lazily so a plain `process` run pays none of the codec import cost.
    if compress_video or compress_pointcloud or pointcloud_cleanup.enabled:
        if compress_video and (compress_pointcloud or pointcloud_cleanup.enabled):
            feature_name = "Video and point-cloud"
            extra_spec = "video,pointcloud"
        elif compress_video:
            feature_name = "Video"
            extra_spec = "video"
        else:
            feature_name = "Point-cloud"
            extra_spec = "pointcloud"
        try:
            from mcap_codec_support.video import VideoEncoderError  # noqa: PLC0415
        except ImportError:
            logger.error(  # noqa: TRY400
                "%s processing requires optional dependencies. "
                "Run PyMcap CLI through `uvx 'pymcap-cli[%s]' ...`.",
                feature_name,
                extra_spec,
            )
            return 1

        try:
            if compress_video:
                from mcap_codec_support.video import EncoderMode  # noqa: PLC0415

                from pymcap_cli.core.processors.video_compress import (  # noqa: PLC0415
                    VideoCompressProcessor,
                )

                extras.append(
                    VideoCompressProcessor(
                        codec=video_codec,
                        quality=video_quality,
                        scale=video_scale,
                        backend=EncoderMode(video_backend),
                        encoder=video_encoder,
                        decode_workers=video_decode_workers,
                    )
                )
            use_fused_cloudini_cleanup = compress_pointcloud
            if pointcloud_cleanup.enabled and not use_fused_cloudini_cleanup:
                from pymcap_cli.core.processors.pointcloud_clean import (  # noqa: PLC0415
                    PointcloudCleanProcessor,
                )

                extras.append(
                    PointcloudCleanProcessor(
                        drop_invalid=pointcloud_cleanup.drop_invalid,
                        sort_field=pointcloud_cleanup.sort_field,
                    )
                )
            if compress_pointcloud:
                from pymcap_cli.core.processors.pointcloud_compress import (  # noqa: PLC0415
                    PointcloudCompressProcessor,
                )

                extras.append(
                    PointcloudCompressProcessor(
                        resolution=pc_resolution,
                        cloudini_version=cloudini_version,
                        drop_invalid=pointcloud_cleanup.drop_invalid,
                        sort_field=pointcloud_cleanup.sort_field,
                        workers=pointcloud_worker_count(),
                    )
                )
        except ImportError:
            logger.error(  # noqa: TRY400
                "%s processing requires optional dependencies. "
                "Run PyMcap CLI through `uvx 'pymcap-cli[%s]' ...`.",
                feature_name,
                extra_spec,
            )
            return 1
        except VideoEncoderError as e:
            logger.error(str(e))  # noqa: TRY400
            return 1

    if dedup_identical and not always_decode_chunk:
        logger.info(
            "Dedup enabled without --always-decode-chunk: intra-input "
            "duplicates inside non-overlapping chunks may slip past."
        )

    # --- Build InputOptions ----------------------------------------------------
    try:
        message_filter = create_message_filter(
            topic=topic,
            exclude_topic=exclude_topic,
            start=start,
            end=end,
            early_bail=early_bail,
        )
    except ValueError as e:
        logger.error(str(e))  # noqa: TRY400
        return 1
    if early_bail and (
        metadata_mode == MetadataMode.INCLUDE
        or attachments_mode == AttachmentsMode.INCLUDE
        or always_decode_chunk
        or extras
    ):
        logger.error(
            "--early-bail requires metadata/attachments exclusion and no decode processors"
        )
        return 1
    input_options = InputOptions.from_message_filter(
        message_filter,
        include_metadata=metadata_mode == MetadataMode.INCLUDE,
        include_attachments=attachments_mode == AttachmentsMode.INCLUDE,
        always_decode_chunk=always_decode_chunk,
        latch_topics=latch,
        latch_from_metadata=latch_from_metadata,
        extra_processors=extras or None,
    )

    # --- Build split routers ---------------------------------------------------
    routers: list[OutputRouter] = []
    if split_duration:
        try:
            duration_ns = parse_duration_ns(split_duration)
        except ValueError:
            logger.exception(f"Error parsing --split-duration {split_duration!r}")
            return 1
        if duration_ns <= 0:
            logger.error("--split-duration must be positive.")
            return 1
        routers.append(DurationSplitProcessor(duration_ns))

    if split_at:
        split_points: list[int] = []
        for ts in split_at:
            try:
                split_points.append(parse_time_arg(ts))
            except ValueError:
                logger.exception(f"Error parsing --split-at {ts!r}")
                return 1
        routers.append(TimestampSplitProcessor(split_points))

    if split_max_size:
        try:
            max_size_bytes = parse_size_bytes(split_max_size)
        except ValueError:
            logger.exception(f"Error parsing --split-max-size {split_max_size!r}")
            return 1
        routers.append(SizeSplitProcessor(max_size_bytes))

    if split_expression:
        try:
            skip_values = tuple(
                parse_message_path_scalar(value, source="--split-skip-value")
                for value in split_skip_value or ()
            )
            routers.append(
                ExpressionSplitProcessor(
                    split_expression,
                    hysteresis_ns=split_hysteresis,
                    hysteresis_count=split_hysteresis_count,
                    trailing_context_ns=split_keep_trailing_context,
                    trailing_context_count=split_keep_trailing_count,
                    variables=variables,
                    skip_values=skip_values,
                    require_value=bool(skip_values) or template_uses_value,
                )
            )
        except MessagePathError:
            logger.exception(f"Error parsing --split-expression {split_expression!r}")
            return 1
        except ValueError:
            logger.exception("Invalid --split-expression option")
            return 1

    output_processors = build_output_processors(
        rechunk_strategy,
        topic_patterns=rechunk_patterns_compiled,
        schema_patterns=rechunk_schema_patterns_compiled,
        incompressible_schema_patterns=incompressible_patterns_compiled,
    )

    # --- Run ------------------------------------------------------------------
    output_options = OutputOptions(
        compression=compression,
        chunk_size=chunk_size,
        zstd_level=zstd_level,
        compression_workers=compression_workers,
        output_processors=output_processors,
        max_chunk_groups=rechunk_max_groups,
        max_chunk_memory_bytes=rechunk_max_memory_bytes,
        routers=routers,
        output_template=output_template if any_split else "",
        overwrite_policy=overwrite_policy,
    )

    try:
        if any_split:
            result = run_processor_multi(
                files=file,
                input_options=input_options,
                output_options=output_options,
            )
        else:
            assert output is not None  # validated above
            result = run_processor(
                files=file,
                output=output,
                input_options=input_options,
                output_options=output_options,
            )
    except Exception:
        logger.exception("Error during processing")
        return 1

    # --- Report ---------------------------------------------------------------
    if len(file) > 1:
        logger.info(f"[green]✓ Successfully processed {len(file)} files![/green]")
    else:
        logger.info("[green]✓ Processing completed successfully![/green]")
    console.print(result.stats)

    dedup_proc = next(
        (p for p in extras if isinstance(p, DedupIdenticalProcessor)),
        None,
    )
    if dedup_proc and dedup_proc.dropped_count:
        console.print(
            f"[dim]Dedup dropped {dedup_proc.dropped_count:,} duplicate message(s).[/dim]"
        )

    if any_split and result.processor.output_manager is not None:
        segments = result.processor.output_manager.segments
        console.print(f"Created {len(segments)} output file(s)")
        for _, segment in sorted(segments.items(), key=lambda x: x[1].index):
            assert segment.writer is not None
            seg_stats = segment.writer.statistics
            console.print(
                f"  [{segment.index}] {segment.path}: "
                f"{seg_stats.message_count:,} messages, "
                f"{bytes_to_human(Path(segment.path).stat().st_size)} "
                f"({seg_stats.chunk_count} chunks)"
            )

    if delete_source:
        if any_split:
            assert result.processor.output_manager is not None
            outputs = [Path(seg.path) for seg in result.processor.output_manager.segments.values()]
        else:
            assert output is not None
            outputs = [output]
        has_unscoped_message_loss = bool(
            start or end or where or dedup_identical or split_expression
        )
        lossy_topic_patterns = (
            [".*"]
            if has_unscoped_message_loss
            else [*(exclude_topic or []), *decimate_rules, *rename_rules]
        )
        return finalize_delete_source(
            sources=list(file),
            outputs=outputs,
            preserved_topic_patterns=topic or [],
            lossy_topic_patterns=lossy_topic_patterns,
        )

    return 0
