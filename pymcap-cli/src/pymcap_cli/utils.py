import io
import re
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from os import fsdecode
from os import name as os_name
from pathlib import Path
from re import Pattern
from socket import gethostname
from typing import IO, TYPE_CHECKING, BinaryIO, Literal, Protocol, cast, overload
from urllib.parse import unquote_to_bytes, urlparse
from urllib.request import url2pathname

if TYPE_CHECKING:
    from urllib.parse import ParseResult

    from _typeshed import WriteableBuffer

from rich import filesize
from rich.console import Console
from rich.progress import (
    BarColumn,
    DownloadColumn,
    Progress,
    TaskID,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
    TransferSpeedColumn,
)
from rich.text import Text
from small_mcap import (
    CompressionType as SmallMcapCompressionType,
)
from small_mcap import (
    InvalidMagicError,
    McapError,
    McapWriter,
    RebuildInfo,
    get_header,
    get_summary,
    read_info_approximate,
    rebuild_summary,
)

from pymcap_cli.constants import DEFAULT_CHUNK_SIZE, DEFAULT_COMPRESSION, NS_TO_SEC
from pymcap_cli.display.osc_utils import OSCProgressColumn
from pymcap_cli.log_setup import ERR
from pymcap_cli.types.types_manual import (
    CompressionName,
    str_to_compression_type,
)

WriterCompression = SmallMcapCompressionType | CompressionName


@dataclass(slots=True)
class McapWriterOptions:
    chunk_size: int = DEFAULT_CHUNK_SIZE
    compression: WriterCompression = DEFAULT_COMPRESSION
    enable_crcs: bool = True
    use_chunking: bool = True
    zstd_level: int | None = None


class McapWriterOptionsLike(Protocol):
    chunk_size: int
    compression: WriterCompression
    enable_crcs: bool
    use_chunking: bool
    zstd_level: int | None


def bytes_to_human(size_bytes: float | None) -> str:
    """Convert bytes to a human-readable format."""
    if size_bytes is None:
        return "N/A"

    return filesize.decimal(int(abs(size_bytes)), separator="")


def format_ts_short(time_ns: int) -> str:
    return datetime.fromtimestamp(time_ns / NS_TO_SEC).strftime("%H:%M:%S.%f")[:-3]


def _writer_compression_to_small_mcap(compression: WriterCompression) -> SmallMcapCompressionType:
    if isinstance(compression, SmallMcapCompressionType):
        return compression
    return str_to_compression_type(compression)


def create_mcap_writer(
    output: BinaryIO,
    options: McapWriterOptionsLike,
    *,
    num_workers: int = 0,
) -> McapWriter:
    return McapWriter(
        output,
        chunk_size=options.chunk_size,
        compression=_writer_compression_to_small_mcap(options.compression),
        enable_crcs=options.enable_crcs,
        use_chunking=options.use_chunking,
        num_workers=num_workers,
        zstd_level=options.zstd_level,
    )


def file_progress(title: str, console: Console | None = None) -> Progress:
    """Create a file processing progress bar with auto-detected OSC 9;4 support.

    Args:
        title: Progress bar title text (also used for terminal title)
        console: Rich console instance. ``None`` routes progress to the shared
            stderr console so it does not pollute piped stdout.

    Returns:
        Configured Rich Progress instance with OSC support if available
    """
    # Strip Rich markup from title for terminal title
    clean_title = Text.from_markup(title).plain

    return Progress(
        TextColumn(title),
        TimeElapsedColumn(),
        BarColumn(),
        TaskProgressColumn(),
        TimeRemainingColumn(),
        DownloadColumn(),
        TransferSpeedColumn(),
        OSCProgressColumn(title=clean_title),
        console=console if console is not None else ERR,
    )


class ProgressTrackingIO(io.RawIOBase, IO[bytes]):
    """Read-only IO[bytes] wrapper that updates progress bar as data is read.

    Wraps a binary stream and automatically updates a Rich progress bar
    using incremental progress tracking. Works correctly for both single-stream
    and multi-stream scenarios (e.g., merging multiple files).

    This class implements the IO[bytes] protocol methods for reading and seeking.
    Write operations are not supported and will raise NotImplementedError.
    This wrapper is not thread-safe.

    Example:
        Basic usage with file reading:

        >>> from pathlib import Path
        >>> with file_progress("Reading MCAP...", console) as progress:
        ...     task = progress.add_task("Processing", total=file_size)
        ...     with Path("data.mcap").open("rb") as f:
        ...         wrapped = ProgressTrackingIO(f, task, progress, f.tell())
        ...         while chunk := wrapped.read(8192):
        ...             process_chunk(chunk)  # Progress bar updates automatically

        Multi-stream usage (e.g., merging files):

        >>> total_size = sum(file_sizes)
        >>> with file_progress("Merging files...", console) as progress:
        ...     task = progress.add_task("Processing", total=total_size)
        ...     wrapped_streams = [
        ...         ProgressTrackingIO(stream, task, progress, stream.tell())
        ...         for stream in input_streams
        ...     ]
        ...     # Process streams in any order - progress advances smoothly
        ...     for stream in wrapped_streams:
        ...         data = stream.read(8192)
    """

    # Minimum bytes between progress updates to reduce overhead
    _UPDATE_THRESHOLD = 1_000_000  # 1MB

    def __init__(
        self,
        stream: IO[bytes],
        progress_task: TaskID,
        progress_obj: Progress,
        initial_offset: int = 0,
    ) -> None:
        """Initialize the progress-tracking wrapper.

        Args:
            stream: The underlying binary stream to wrap
            progress_task: The Rich progress task ID to update
            progress_obj: The Rich Progress instance
            initial_offset: Current position in stream (use stream.tell() for multi-stream)
        """
        self._stream = stream
        self._progress_task = progress_task
        self._progress = progress_obj
        self._last_position = initial_offset
        self._max_position = initial_offset
        self._pending_delta = 0

    def _advance_to(self, position: int) -> None:
        # Advance only on forward progress so re-reads (e.g. summary scan then
        # rewind to the data section) don't push the bar past 100%.
        if position <= self._max_position:
            return
        self._pending_delta += position - self._max_position
        self._max_position = position
        if self._pending_delta >= self._UPDATE_THRESHOLD:
            self._progress.advance(self._progress_task, self._pending_delta)
            self._pending_delta = 0

    def mark_read_to(self, position: int) -> None:
        """Account for bytes read out-of-band (e.g. a worker ``os.pread`` that
        bypassed this wrapper) so the progress bar still reaches 100%.
        """
        self._advance_to(position)

    def flush_progress(self) -> None:
        """Flush any pending progress updates."""
        if self._pending_delta > 0:
            self._progress.advance(self._progress_task, self._pending_delta)
            self._pending_delta = 0

    def read(self, size: int = -1) -> bytes:
        data = self._stream.read(size)
        if data:
            self._last_position += len(data)
            self._advance_to(self._last_position)
        return data

    def readinto(self, b: "WriteableBuffer") -> int | None:
        result: int | None = cast("io.RawIOBase", self._stream).readinto(b)
        if result is not None and result > 0:
            self._last_position += result
            self._advance_to(self._last_position)
        return result

    def readable(self) -> bool:
        """Return whether the stream is readable."""
        return True

    def seek(self, offset: int, whence: int = 0) -> int:
        result = self._stream.seek(offset, whence)
        self._last_position = result
        self._advance_to(result)
        return result

    def tell(self) -> int:
        """Return current position."""
        return self._last_position

    def seekable(self) -> bool:
        """Return whether the stream is seekable."""
        return self._stream.seekable()

    def close(self) -> None:
        """Close the underlying stream."""
        self._stream.close()

    @property
    def closed(self) -> bool:
        """Return whether the stream is closed."""
        return self._stream.closed

    def flush(self) -> None:
        """Flush the stream (no-op for read-only)."""
        self._stream.flush()

    def writable(self) -> bool:
        """Return whether the stream is writable (always False)."""
        return False

    def fileno(self) -> int:
        """Return underlying file descriptor."""
        return self._stream.fileno()

    def isatty(self) -> bool:
        """Return whether this is a tty device."""
        return self._stream.isatty()


def rebuild_info(
    f: IO[bytes], file_size: int, *, exact_sizes: bool = False, console: Console | None = None
) -> RebuildInfo:
    """Rebuild MCAP summary, preferring index-based read when possible.

    For ``exact_sizes=False``, tries the index-based ``read_info_approximate`` first
    (only reads summary + per-chunk MessageIndex records — orders of magnitude faster
    on large files). Falls back to a full data-section scan via ``rebuild_summary``
    when the file has no usable summary or no chunks.

    Args:
        f: Input file stream
        file_size: Total file size for progress tracking
        exact_sizes: Whether to calculate exact sizes (True) or estimate from indexes (False)

    Returns:
        Info (RebuildInfo) with header, summary, and channel_sizes
    """
    if not exact_sizes:
        start_offset = f.tell()
        approximate = read_info_approximate(f)
        if approximate is not None and approximate.chunk_information:
            return approximate
        f.seek(start_offset)

    with file_progress("[bold blue]Rebuilding MCAP info...", console) as progress:
        task = progress.add_task("Processing", total=file_size)

        # Wrap stream to track progress
        wrapped_stream = ProgressTrackingIO(f, task, progress, f.tell())

        result = rebuild_summary(
            wrapped_stream,
            validate_crc=False,
            calculate_channel_sizes=True,
            exact_sizes=exact_sizes,
        )

        # Flush any pending progress updates before completing
        wrapped_stream.flush_progress()

        # Complete progress
        progress.update(task, completed=file_size, visible=False)

    return result


def read_info(f: IO[bytes]) -> RebuildInfo:
    """Read existing MCAP summary from file.

    Args:
        f: Input file stream

    Returns:
        Info (RebuildInfo) with header, summary, and no channel_sizes
    """
    header = get_header(f)
    summary = get_summary(f)
    if summary is None:
        raise McapError("No valid summary section found")
    return RebuildInfo(header=header, summary=summary)


def read_or_rebuild_info(
    f: IO[bytes],
    file_size: int,
    *,
    rebuild: bool = False,
    exact_sizes: bool = False,
    console: Console | None = None,
) -> RebuildInfo:
    """Read MCAP info, falling back to rebuild on invalid magic or errors.

    Args:
        f: Input file stream
        file_size: Total file size for progress tracking
        rebuild: Force rebuild instead of reading summary
        exact_sizes: Calculate exact message sizes (requires rebuild)
        console: Rich console instance for progress output

    Returns:
        RebuildInfo with header, summary, and optional channel_sizes
    """
    if rebuild:
        return rebuild_info(f, file_size, exact_sizes=exact_sizes, console=console)
    try:
        return read_info(f)
    except (InvalidMagicError, McapError, AssertionError):
        f.seek(0)
        return rebuild_info(f, file_size, exact_sizes=exact_sizes, console=console)


class MetadataMode(str, Enum):
    """Metadata inclusion mode."""

    INCLUDE = "include"
    EXCLUDE = "exclude"


class AttachmentsMode(str, Enum):
    """Attachments inclusion mode."""

    INCLUDE = "include"
    EXCLUDE = "exclude"


_TIME_DURATION_RE = re.compile(r"^([+-]?)([0-9]*\.?[0-9]+(?:ns|us|ms|s|m|h))$")


@dataclass(frozen=True, slots=True)
class RelativeTime:
    """A time anchored to the file's start or end with a signed offset.

    Resolved against the input MCAP's summary statistics by
    ``TimeFilterProcessor.initialize`` once the global time range is known.
    """

    anchor: Literal["start", "end"]
    offset_ns: int

    def resolve(self, start_ns: int, end_ns: int) -> int:
        anchor_ns = start_ns if self.anchor == "start" else end_ns
        return anchor_ns + self.offset_ns


@overload
def parse_time_arg(time_str: str, *, allow_relative: Literal[False] = False) -> int: ...


@overload
def parse_time_arg(time_str: str, *, allow_relative: Literal[True]) -> int | RelativeTime: ...


def parse_time_arg(time_str: str, *, allow_relative: bool = False) -> int | RelativeTime:
    """Parse an absolute timestamp or, when enabled, a recording-relative bound.

    Absolute forms are integer nanoseconds, unit-suffixed values such as
    ``20ns`` / ``500ms`` / ``20s``, and RFC3339 timestamps.

    Relative anchors:
      ``+5s``        — 5 s after file start
      ``-30s``       — 30 s before file end
      ``@5s``        — 5 s after file start (sugar for ``start+5s``)
      ``start+5s``   — 5 s after file start
      ``start-1s``   — 1 s before file start (rarely useful but accepted)
      ``end-30s``    — 30 s before file end
      ``end+0``      — file end exactly

    The offset accepts the same suffixes as ``parse_duration_ns``
    (``ns``/``us``/``ms``/``s``/``m``/``h`` plus bare seconds).
    """
    from pymcap_cli.types.duration import parse_duration_ns  # noqa: PLC0415

    if not time_str:
        return 0

    stripped = time_str.strip()

    if allow_relative:
        # Relative-anchor sugar: leading @ -> start+
        if stripped.startswith("@"):
            offset = parse_duration_ns(stripped[1:])
            return RelativeTime(anchor="start", offset_ns=offset)

        for prefix in ("start", "end"):
            if stripped.startswith(prefix):
                rest = stripped[len(prefix) :].strip()
                if not rest:
                    return RelativeTime(anchor=prefix, offset_ns=0)
                sign_char = rest[0]
                if sign_char in ("+", "-"):
                    offset = parse_duration_ns(rest[1:].strip())
                    if sign_char == "-":
                        offset = -offset
                    return RelativeTime(anchor=prefix, offset_ns=offset)

    duration_match = _TIME_DURATION_RE.fullmatch(stripped)
    if duration_match:
        sign, duration = duration_match.groups()
        duration_ns = parse_duration_ns(duration)
        if sign and allow_relative:
            if sign == "+":
                return RelativeTime(anchor="start", offset_ns=duration_ns)
            return RelativeTime(anchor="end", offset_ns=-duration_ns)
        if not sign:
            return duration_ns

    # Try parsing as integer nanoseconds first
    try:
        return int(stripped)
    except ValueError:
        pass

    # Try parsing as RFC3339 date
    try:
        dt = datetime.fromisoformat(stripped.replace("Z", "+00:00"))
        return int(dt.timestamp() * NS_TO_SEC)
    except ValueError:
        relative_help = " or a relative bound like '+5s' / '-30s' / 'start+5s'"
        if not allow_relative:
            relative_help = ""
        raise ValueError(
            f"Invalid time format: {time_str}. Use nanoseconds, a unit-suffixed "
            f"value like '20s', RFC3339{relative_help}."
        ) from None


def compile_topic_patterns(patterns: list[str]) -> list[Pattern[str]]:
    """Compile topic regex patterns."""
    compiled = []
    for pattern in patterns:
        try:
            compiled.append(re.compile(pattern, re.IGNORECASE))
        except re.error as e:
            raise ValueError(f"Invalid regex pattern '{pattern}': {e}") from e

    return compiled


@overload
def parse_timestamp_args(
    date_or_nanos: str,
    seconds: int,
    nanoseconds: int,
    *,
    allow_relative: Literal[False] = False,
) -> int | None: ...


@overload
def parse_timestamp_args(
    date_or_nanos: str,
    seconds: int,
    nanoseconds: int,
    *,
    allow_relative: Literal[True],
) -> int | RelativeTime | None: ...


def parse_timestamp_args(
    date_or_nanos: str,
    seconds: int,
    nanoseconds: int,
    *,
    allow_relative: bool = False,
) -> int | RelativeTime | None:
    """Parse timestamp with precedence: date_or_nanos > seconds > nanoseconds.

    Returns ``None`` if no time filter is specified (all args are empty/zero).
    The string form accepts absolute unit values such as ``20s``. It may also
    be a relative bound (``+5s``, ``-30s``, ``@5s``, ``start+5s``,
    ``end-30s``) when ``allow_relative`` is true; the integer/seconds forms
    always produce an absolute nanosecond timestamp.
    """
    if date_or_nanos:
        return parse_time_arg(date_or_nanos, allow_relative=allow_relative)
    if seconds != 0:
        return seconds * NS_TO_SEC
    if nanoseconds != 0:
        return nanoseconds
    return None


def confirm_output_overwrite(output: Path, force: bool) -> bool:
    """Return whether overwriting was forced or explicitly confirmed.

    Args:
        output: Output file path
        force: If True, skip confirmation

    Raises:
        SystemExit: If user declines to overwrite
    """
    if output.exists() and not force:
        response = input(f"Output file '{output}' already exists. Overwrite? [y/N]: ")
        if response.lower() not in ("y", "yes"):
            ERR.print("Aborted.")
            raise SystemExit(1)
        return True
    return force


def file_url_to_path(parsed: "ParseResult") -> str:
    """Decode a file URI, preserving native paths and filename bytes."""
    path = parsed.path
    if parsed.netloc and parsed.netloc.lower() != "localhost":
        if os_name == "nt":
            if re.fullmatch(r"[A-Za-z][:|]", parsed.netloc):
                return url2pathname(f"/{parsed.netloc}{path}")
            # Native decoders can reinterpret UNC hosts and colons on older Python versions.
            return fsdecode(unquote_to_bytes(f"//{parsed.netloc}{path}")).replace("/", "\\")
        if parsed.netloc.lower() != gethostname().lower():
            raise ValueError("Non-local file URI authorities are only supported on Windows")
    if os_name == "nt":
        return url2pathname(path)
    return fsdecode(unquote_to_bytes(path))


def output_overwrites_input(input_path: str, output: Path) -> bool:
    """Return True if local input and output refer to the same file, including hard links.

    Opening such an output with ``"wb"`` truncates the source before it is read,
    destroying the data. URL inputs never collide with a local output.
    """
    parsed = urlparse(input_path)
    if parsed.scheme in ("http", "https"):
        return False
    input_file = Path(file_url_to_path(parsed) if parsed.scheme == "file" else input_path)
    if input_file.resolve() == output.resolve():
        return True
    try:
        return input_file.samefile(output)
    except FileNotFoundError:
        return False


def is_utf8_path(path: str) -> bool:
    """Whether a path can be stored as text; Linux allows file names with any bytes."""
    try:
        path.encode()
    except UnicodeEncodeError:
        return False
    return True
