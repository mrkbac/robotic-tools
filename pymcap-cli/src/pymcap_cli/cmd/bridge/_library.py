"""Path-safe recording library and shared Foxglove playback sessions."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import re
import stat
from contextlib import ExitStack, suppress
from dataclasses import dataclass, replace
from http import HTTPStatus
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol
from urllib.parse import parse_qs, urlsplit

from robo_ws_bridge import (
    ConnectionState,
    PlaybackCommand,
    PlaybackControlRequest,
    PlaybackStatus,
    StatusLevel,
    WebSocketBridgeEndpoint,
    install_invalid_handshake_log_filter,
)
from robo_ws_bridge import (
    PlaybackState as FoxglovePlaybackState,
)
from small_mcap import McapFile
from typing_extensions import Self
from websockets.asyncio.server import Server, ServerConnection, serve
from websockets.datastructures import Headers
from websockets.http11 import Request, Response
from websockets.typing import Subprotocol

from pymcap_cli.cmd.bridge._playback import (
    PlaybackController,
    PlaybackError,
    PlaybackStats,
    PreparedPlayback,
    prepare_playback,
    publish_playback_snapshot,
    run_playback,
)
from pymcap_cli.cmd.bridge._playback_transforms import (
    create_playback_preset_config,
    create_playback_transform_plan,
)
from pymcap_cli.cmd.bridge.serve import BridgeServerPlaybackSink
from pymcap_cli.core.rosbag2_layout import expand_bag_paths, find_bag_splits
from pymcap_cli.utils import is_utf8_path

if TYPE_CHECKING:
    from collections.abc import Mapping

    from pymcap_cli.cmd.bridge._playback import PlaybackSink, PlaybackTransformPlan
    from pymcap_cli.cmd.bridge._playback_transforms import PlaybackTransformConfig
    from pymcap_cli.core.message_filter import MessageFilterOptions
    from pymcap_cli.index.derived import JsonValue

logger = logging.getLogger(__name__)

_MAX_FILES_PER_SESSION = 32
_PLAYBACK_STATUS_ID = "playback"
_PLAYBACK_DEGRADED_STATUS_ID = "playback-degraded"
_RECOVERY_STATUS_ID = "incomplete-mcap"
SessionPreset = Literal["none", "compress", "decompress", "fast", "low"]


@dataclass(frozen=True, slots=True)
class RecordingRequest:
    files: tuple[Path, ...]
    preset: SessionPreset | None


class PlaybackRunner(Protocol):
    async def __call__(
        self,
        prepared: PreparedPlayback,
        sink: PlaybackSink,
        *,
        speed: float,
        loop: bool,
        show_status: bool,
        transform_plan: PlaybackTransformPlan | None = None,
        controller: PlaybackController | None = None,
        stats: PlaybackStats | None = None,
        start_time_ns: int | None = None,
        recordings: tuple[McapFile, ...] | None = None,
    ) -> PlaybackStats: ...


def _open_recordings(files: tuple[Path, ...]) -> tuple[McapFile, ...]:
    with ExitStack() as stack:
        recordings = tuple(stack.enter_context(McapFile.open(path, recover=True)) for path in files)
        stack.pop_all()
    return recordings


def _open_local_recordings(files: tuple[str, ...]) -> tuple[McapFile, ...] | None:
    paths: list[Path] = []
    for file in files:
        parsed = urlsplit(file)
        if parsed.scheme not in {"", "file"}:
            return None
        paths.append(Path(parsed.path))
    return _open_recordings(tuple(paths))


_INDEX_HTML = """\
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="color-scheme" content="light dark">
  <title>MCAP recordings</title>
  <link rel="stylesheet" href="/style.css">
</head>
<body>
  <main>
    <h1>MCAP recordings</h1>
    <p class="muted">Open one recording, or select several to merge them by log time.</p>
    <div class="toolbar">
      <a id="open" class="button" aria-disabled="true">Open selected in Foxglove</a>
      <label class="preset">
        Playback
        <select id="preset">
          <option value="">Server default</option>
          <option value="none">Original</option>
          <option value="compress">Compressed</option>
          <option value="fast">Fast</option>
          <option value="low">Low bandwidth</option>
          <option value="decompress">Decompressed</option>
        </select>
      </label>
      <span id="status" class="muted">No recording selected</span>
    </div>
    <div id="recordings" class="recordings"></div>
  </main>
  <script src="/app.js"></script>
</body>
</html>
"""

_STYLE_CSS = """\
:root {
  color-scheme: light dark;
  --bg: #fafafa;
  --fg: #191919;
  --muted: #707070;
  --card: #fff;
  --border: #ddd;
  --accent: #2368d8;
}
@media (prefers-color-scheme: dark) {
  :root {
    --bg: #111;
    --fg: #eee;
    --muted: #999;
    --card: #191919;
    --border: #333;
    --accent: #79adff;
  }
}
body {
  margin: 0;
  background: var(--bg);
  color: var(--fg);
  font: 15px/1.5 system-ui, sans-serif;
}
main { max-width: 900px; margin: 0 auto; padding: 2rem 1rem; }
h1 { margin: 0; }
.muted { color: var(--muted); }
.toolbar {
  position: sticky;
  top: 0;
  display: flex;
  flex-wrap: wrap;
  gap: .5rem;
  align-items: center;
  padding: 1rem 0;
  background: var(--bg);
}
.button {
  display: inline-block;
  padding: .45rem .75rem;
  border: 1px solid var(--border);
  border-radius: 6px;
  background: var(--card);
  color: var(--fg);
  cursor: pointer;
  text-decoration: none;
}
.button:hover { border-color: var(--accent); }
.button[aria-disabled="true"] { opacity: .45; pointer-events: none; }
.preset {
  display: flex;
  gap: .4rem;
  align-items: center;
  color: var(--muted);
}
select {
  padding: .4rem .5rem;
  border: 1px solid var(--border);
  border-radius: 6px;
  background: var(--card);
  color: var(--fg);
}
#status { margin-left: .5rem; }
.recordings { display: grid; gap: .4rem; }
.recording {
  display: grid;
  grid-template-columns: auto 1fr auto;
  gap: .75rem;
  align-items: center;
  padding: .7rem .8rem;
  border: 1px solid var(--border);
  border-radius: 7px;
  background: var(--card);
}
.recording-main { min-width: 0; }
.path {
  display: block;
  color: var(--fg);
  font: 13px/1.4 ui-monospace, monospace;
  overflow-wrap: anywhere;
  text-decoration: none;
}
.path:hover { color: var(--accent); text-decoration: underline; }
.details { margin-top: .15rem; font-size: 12px; }
.size { color: var(--muted); white-space: nowrap; }
"""

_APP_JS = """\
(() => {
  const list = document.getElementById("recordings");
  const status = document.getElementById("status");
  const open = document.getElementById("open");
  const preset = document.getElementById("preset");

  const selected = () =>
    [...document.querySelectorAll('input[name="recording"]:checked')].map((item) => item.value);

  const query = (files) => {
    const params = new URLSearchParams();
    for (const file of files) params.append("file", file);
    if (preset.value) params.set("preset", preset.value);
    return params;
  };

  const websocketUrl = (files) => {
    const firstName = files[0].split("/").at(-1);
    const label = files.length === 1 ? firstName : `${firstName} +${files.length - 1}`;
    const websocket = new URL(`/ws/${encodeURIComponent(label)}`, window.location.href);
    websocket.protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
    websocket.search = query(files).toString();
    return websocket;
  };

  const foxgloveUrl = (websocket) => {
    const foxglove = new URL("foxglove://open");
    foxglove.searchParams.set("ds", "foxglove-websocket");
    foxglove.searchParams.set("ds.url", websocket);
    return foxglove;
  };

  const openFoxglove = (event) => {
    event.preventDefault();
    window.location.href = foxgloveUrl(event.currentTarget.href).toString();
  };

  open.addEventListener("click", openFoxglove);

  const updateRecordingLinks = () => {
    for (const path of document.querySelectorAll("a.path")) {
      path.href = websocketUrl([path.dataset.recording]).toString();
    }
  };

  const updateOpenLink = () => {
    updateRecordingLinks();
    const files = selected();
    if (!files.length) {
      open.removeAttribute("href");
      open.setAttribute("aria-disabled", "true");
      status.textContent = "No recording selected";
      return;
    }
    open.href = websocketUrl(files).toString();
    open.setAttribute("aria-disabled", "false");
    status.textContent = files.length === 1
      ? "1 recording selected"
      : `${files.length} recordings selected`;
  };
  preset.addEventListener("change", updateOpenLink);

  const formatSize = (bytes) => {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 ** 2) return `${(bytes / 1024).toFixed(1)} KiB`;
    if (bytes < 1024 ** 3) return `${(bytes / 1024 ** 2).toFixed(1)} MiB`;
    return `${(bytes / 1024 ** 3).toFixed(1)} GiB`;
  };

  const formatDuration = (durationNs) => {
    const seconds = Number(BigInt(durationNs)) / 1e9;
    if (seconds < 60) {
      const digits = seconds < 1 ? 3 : seconds < 10 ? 1 : 0;
      return `${seconds.toFixed(digits)} s`;
    }
    if (seconds < 3600) return `${(seconds / 60).toFixed(1)} min`;
    if (seconds < 86400) return `${(seconds / 3600).toFixed(1)} h`;
    return `${(seconds / 86400).toFixed(1)} d`;
  };

  const formatTimestamp = (timestampNs) => {
    const nanoseconds = BigInt(timestampNs);
    if (nanoseconds < 946684800000000000n) {
      return formatDuration(timestampNs);
    }
    return new Date(Number(nanoseconds / 1000000n)).toLocaleString();
  };

  const loadDetails = () => {
    fetch("/api/recordings/details")
      .then((response) => response.json())
      .then((value) => {
        for (const [recording, details] of Object.entries(value.details)) {
          const target = document.querySelector(
            `.details[data-recording="${CSS.escape(recording)}"]`
          );
          if (!target) continue;
          if (!details) {
            target.textContent = "No indexed summary";
            continue;
          }
          if (!details.messageCount) {
            target.textContent = "Empty recording";
            continue;
          }
          target.textContent = [
            `${formatTimestamp(details.startTimeNs)} → ${formatTimestamp(details.endTimeNs)}`,
            formatDuration(details.durationNs),
            `${details.messageCount.toLocaleString()} messages`,
            `${details.channelCount.toLocaleString()} channels`,
          ].join(" · ");
        }
      })
      .catch(() => {});
  };

  fetch("/api/recordings")
    .then((response) => response.json())
    .then((value) => {
      if (!value.recordings.length) {
        list.innerHTML = '<p class="muted">No .mcap files found.</p>';
        return;
      }
      for (const recording of value.recordings) {
        const label = document.createElement("label");
        label.className = "recording";
        const checkbox = document.createElement("input");
        checkbox.type = "checkbox";
        checkbox.name = "recording";
        checkbox.value = recording.path;
        checkbox.onchange = updateOpenLink;
        const main = document.createElement("div");
        main.className = "recording-main";
        const path = document.createElement("a");
        path.className = "path";
        path.textContent = recording.path;
        path.dataset.recording = recording.path;
        path.href = websocketUrl([recording.path]).toString();
        path.addEventListener("click", openFoxglove);
        const details = document.createElement("div");
        details.className = "details muted";
        details.dataset.recording = recording.path;
        details.textContent = "Loading summary…";
        main.append(path, details);
        const size = document.createElement("span");
        size.className = "size";
        size.textContent = formatSize(recording.sizeBytes);
        label.append(checkbox, main, size);
        list.append(label);
      }
      updateOpenLink();
      loadDetails();
    })
    .catch(() => { list.innerHTML = '<p class="muted">Could not load recordings.</p>'; });

  updateOpenLink();
})();
"""


@dataclass(frozen=True, slots=True)
class RecordingEntry:
    path: str
    size_bytes: int


@dataclass(frozen=True, slots=True)
class RecordingFile:
    """One file of a recording, which has several when it is a split ROS 2 bag.

    ``path`` names it below the library's root, ``file`` is where it is. ``recording`` names the
    recording: the folder of a ROS 2 bag, else the same as ``path``.
    """

    recording: str
    path: str
    file: str
    size_bytes: int
    mtime_ns: int


@dataclass(frozen=True, slots=True)
class RecordingDetails:
    start_time_ns: int
    end_time_ns: int
    duration_ns: int
    message_count: int
    channel_count: int

    def to_json(self) -> Mapping[str, JsonValue]:
        return {
            "startTimeNs": str(self.start_time_ns),
            "endTimeNs": str(self.end_time_ns),
            "durationNs": str(self.duration_ns),
            "messageCount": self.message_count,
            "channelCount": self.channel_count,
        }


@dataclass(frozen=True, slots=True)
class _SelectedRecordings:
    paths: dict[str, Path]
    entries: tuple[RecordingEntry, ...]


class RecordingLibrary:
    """Discover and safely resolve MCAP files beneath one root directory."""

    def __init__(self, root: Path) -> None:
        if not root.is_dir():
            raise ValueError(f"{root} is not a directory")
        self.root = root.resolve()
        self._selected: _SelectedRecordings | None = None
        self._details_cache: dict[
            str, tuple[tuple[tuple[str, int, int], ...], RecordingDetails | None]
        ] = {}
        self._reported: set[Path] = set()

    @classmethod
    def from_paths(cls, paths: tuple[Path, ...]) -> Self:
        if not paths:
            raise ValueError("At least one MCAP input is required")
        resolved_paths = tuple(path.resolve() for path in paths)
        root = Path(os.path.commonpath(path.parent for path in resolved_paths))
        library = cls(root)
        selected_paths: dict[str, Path] = {}
        entries: list[RecordingEntry] = []
        for path in resolved_paths:
            splits = find_bag_splits(path) if path.is_dir() else []
            is_mcap = path.is_file() and path.suffix.lower() == ".mcap"
            if not is_mcap and not splits:
                raise ValueError(f"MCAP file does not exist: {path}")
            if not is_utf8_path(str(path)):
                raise ValueError(f"File name is not valid UTF-8: {str(path)!a}")
            relative = path.relative_to(root).as_posix()
            if relative in selected_paths:
                raise ValueError(f"duplicate file selection: {path}")
            selected_paths[relative] = path
            entries.append(
                RecordingEntry(
                    path=relative,
                    size_bytes=(
                        sum(split.stat().st_size for split in splits)
                        if splits
                        else path.stat().st_size
                    ),
                )
            )
        library._selected = _SelectedRecordings(selected_paths, tuple(entries))
        return library

    def scan_roots(self) -> tuple[Path, ...]:
        """The folder, or the selected files, which can be anywhere below ``root``."""
        if self._selected is None:
            return (self.root,)
        return tuple(self._selected.paths.values())

    def files(self) -> tuple[RecordingFile, ...]:
        """All files, without those deleted since the selection.

        The files of one recording follow each other, in the order they were recorded.
        """
        if self._selected is None:
            found = self._discover()
            return tuple(
                file for path in sorted(found, key=_natural_path_key) for file in found[path]
            )
        return tuple(
            file
            for recording, path in self._selected.paths.items()
            for file in self._read_recording(recording, path, path)
        )

    def find_recording(self, recording: str) -> tuple[RecordingFile, ...]:
        """The files of the recording with this name, none if there is no such recording."""
        try:
            path = self.resolve([recording])[0]
        except (ValueError, OSError):
            return ()
        return self._read_recording(recording, path, self.root if self._selected is None else path)

    def _read_recording(
        self, recording: str, path: Path, folder: Path
    ) -> tuple[RecordingFile, ...]:
        """The files of the recording at ``path``, a file or a ROS 2 bag, without deleted ones.

        A bag's links to files outside ``folder`` are left out.
        """
        if not path.is_dir():
            return _read_files(recording, {recording: path})
        try:
            splits = find_bag_splits(path)
        except ValueError as exc:  # by now it has two files for one split
            self._report_once(path, f"Left out a recording: {exc}")
            return ()
        files: dict[Path, str] = {}
        for split in splits:
            file = Path(os.path.realpath(split))
            if file.is_relative_to(folder):
                files.setdefault(file, f"{recording}/{split.name}")  # another split can link to it
            else:
                self._report_once(split, f"Left out {split}, a link to outside of {folder}")
        return _read_files(recording, {name: file for file, name in files.items()})

    def _report_once(self, path: Path, problem: str) -> None:
        if path not in self._reported:
            self._reported.add(path)
            logger.warning(problem)

    def find_file(self, logical_path: str) -> Path | None:
        """Where the file with this ``path`` is."""
        recording = logical_path
        if self._selected is not None and logical_path not in self._selected.paths:
            recording = logical_path.rpartition("/")[0]
        for file in self.find_recording(recording):
            if file.path == logical_path:
                return Path(file.file)
        return None

    def recordings(self) -> tuple[RecordingEntry, ...]:
        if self._selected is not None:
            return self._selected.entries
        found = self._discover()
        return tuple(
            RecordingEntry(path=path, size_bytes=sum(file.size_bytes for file in found[path]))
            for path in sorted(found, key=_natural_path_key)
        )

    def _discover(self) -> dict[str, tuple[RecordingFile, ...]]:
        """The files of each recording, by its path below the root.

        Works on strings, because ``Path`` takes most of the time in a tree of many recordings.
        """
        files: dict[str, tuple[RecordingFile, ...]] = {}
        bags: dict[str, tuple[RecordingFile, ...]] = {}
        bag_files: set[str] = set()  # also left out where another folder has a link to them
        root = str(self.root)
        prefix = root if root.endswith(os.sep) else root + os.sep
        directories = [root]
        while directories:
            directory = directories.pop()
            found: dict[str, os.stat_result] = {}
            has_splits = False
            bag_name = directory.rpartition(os.sep)[2]
            try:
                with os.scandir(directory) as entries:
                    for entry in entries:
                        if entry.is_dir(follow_symlinks=False):
                            directories.append(entry.path)
                            continue
                        if not entry.name.lower().endswith(".mcap"):
                            continue
                        with suppress(OSError):  # deleted meanwhile, or a dangling link
                            path = entry.path
                            stats = entry.stat()
                            if entry.is_symlink():
                                path = os.path.realpath(path)
                                if not (path.startswith(prefix) and path.lower().endswith(".mcap")):
                                    continue
                            if stat.S_ISREG(stats.st_mode) and is_utf8_path(path):
                                found[path] = stats
                                has_splits |= entry.name.startswith(bag_name)
            except OSError:
                continue  # deleted meanwhile, or not readable
            if has_splits and directory != root:
                splits: list[Path] = []
                with suppress(ValueError):  # two files for one split, listed as they are
                    splits = find_bag_splits(Path(directory))
                bag = _logical_path(directory, prefix)
                in_bag: dict[str, RecordingFile] = {}
                for split in splits:
                    path = os.path.realpath(split)
                    stats = found.get(path)
                    if stats is not None and path not in in_bag:  # another split can link to it
                        in_bag[path] = RecordingFile(
                            bag, f"{bag}/{split.name}", path, stats.st_size, stats.st_mtime_ns
                        )
                if in_bag:
                    bag_files.update(in_bag)
                    bags[bag] = tuple(in_bag.values())
            for path, stats in found.items():
                logical_path = _logical_path(path, prefix)
                files[logical_path] = (
                    RecordingFile(
                        logical_path, logical_path, path, stats.st_size, stats.st_mtime_ns
                    ),
                )
        for path in bag_files:
            files.pop(_logical_path(path, prefix), None)
        return files | bags

    def recording_details(
        self,
        requested: list[str] | None = None,
    ) -> dict[str, RecordingDetails | None]:
        paths = [entry.path for entry in self.recordings()] if requested is None else requested
        details: dict[str, RecordingDetails | None] = {}
        for logical_path in paths:
            path = self.resolve([logical_path])[0]
            files = find_bag_splits(path) if path.is_dir() else [path]
            fingerprint = tuple(
                (str(file), stat.st_size, stat.st_mtime_ns)
                for file in files
                for stat in (file.stat(),)
            )
            cached = self._details_cache.get(logical_path)
            if cached is not None and cached[0] == fingerprint:
                details[logical_path] = cached[1]
                continue
            value = _read_recording_details(files)
            self._details_cache[logical_path] = (fingerprint, value)
            details[logical_path] = value
        return details

    def resolve(self, requested: list[str]) -> tuple[Path, ...]:
        if not requested:
            raise ValueError("At least one file is required")
        if len(requested) > _MAX_FILES_PER_SESSION:
            raise ValueError(f"At most {_MAX_FILES_PER_SESSION} files may be opened together")

        if self._selected is not None:
            resolved_files: list[Path] = []
            seen: set[Path] = set()
            for raw_path in requested:
                candidate = self._selected.paths.get(raw_path)
                if candidate is None:
                    raise ValueError(f"Recording is not available: {raw_path}")
                if candidate in seen:
                    raise ValueError(f"duplicate file selection: {raw_path}")
                seen.add(candidate)
                resolved_files.append(candidate)
            return tuple(resolved_files)

        resolved_files: list[Path] = []
        seen: set[Path] = set()
        for raw_path in requested:
            relative = Path(raw_path)
            if relative.is_absolute():
                raise ValueError(
                    "Only relative MCAP file paths and rosbag2 directories are allowed"
                )
            candidate = Path(os.path.realpath(self.root / relative))
            try:
                candidate.relative_to(self.root)
            except ValueError as exc:
                raise ValueError(f"File is outside the recording root: {raw_path}") from exc
            is_mcap = candidate.is_file() and relative.suffix.lower() == ".mcap"
            is_bag = candidate.is_dir() and bool(find_bag_splits(candidate))
            if not is_mcap and not is_bag:
                if candidate.is_dir():
                    raise ValueError(f"Directory is not a rosbag2 MCAP recording: {raw_path}")
                raise ValueError(f"MCAP file does not exist: {raw_path}")
            if candidate in seen:
                raise ValueError(f"duplicate file selection: {raw_path}")
            seen.add(candidate)
            resolved_files.append(candidate)
        return tuple(resolved_files)


class RecordingSession:
    """One independent playback session for an ordered set of recordings."""

    def __init__(
        self,
        files: tuple[Path, ...],
        prepared: PreparedPlayback,
        transform_plan: PlaybackTransformPlan | None,
        endpoint: WebSocketBridgeEndpoint,
        sink: BridgeServerPlaybackSink,
        *,
        speed: float,
        loop: bool,
        show_status: bool = False,
        playback_runner: PlaybackRunner = run_playback,
        recordings: tuple[McapFile, ...] | None = None,
    ) -> None:
        self.files = files
        self.prepared = prepared
        self.transform_plan = transform_plan
        self.endpoint = endpoint
        self.sink = sink
        self.speed = speed
        self.loop = loop
        self.show_status = show_status
        self._playback_runner = playback_runner
        self.controller = PlaybackController(is_looping=loop, speed=speed)
        self.stats = PlaybackStats()
        self.timeline_start_ns = max(
            prepared.recording_start_ns,
            prepared.resolved_filter.start_time_ns,
        )
        self.timeline_end_ns = min(
            prepared.recording_end_ns,
            prepared.resolved_filter.end_time_ns,
        )
        self._start_time_ns = self.timeline_start_ns
        self.error: str | None = None
        self._snapshot_time_ns: int | None = None
        self._task: asyncio.Task[None] | None = None
        self._has_degraded_status = False
        self._control_lock = asyncio.Lock()
        self._recordings = (
            _open_local_recordings(prepared.files) if recordings is None else recordings
        )
        self.supports_playback_controls = bool(self._recordings) and all(
            recording.supports_reverse for recording in self._recordings or ()
        )
        if self.supports_playback_controls:
            self.endpoint.on_playback_control(self.handle_playback_control)
        self.sink.on_timeline_started(self._handle_timeline_started)

        output_channels = prepared.channels if transform_plan is None else transform_plan.channels
        topics_by_channel_id = {
            sink.channel_ids[channel]: channel.topic for channel in output_channels
        }

        async def publish_subscription_snapshot(
            _state: ConnectionState,
            _subscription_id: int,
            channel_id: int,
        ) -> None:
            topic = topics_by_channel_id.get(channel_id)
            if topic is None:
                return
            if self.controller.state != "Paused" and self.stats.state != "Finished":
                return
            current_time_ns = self.sink.current_time_ns
            if current_time_ns is None:
                current_time_ns = max(self._start_time_ns, self.stats.playhead_ns)
            await publish_playback_snapshot(
                self.prepared,
                self.sink,
                timestamp_ns=current_time_ns,
                transform_plan=self.transform_plan,
                topics={topic},
                recordings=self._recordings,
            )
            await self.endpoint.publish_time(current_time_ns)

        if self.supports_playback_controls:
            self.endpoint.on_subscribe(publish_subscription_snapshot)

        recovery_warning = next(
            (
                warning
                for recording in self._recordings or ()
                if (warning := recording.recovery_warning) is not None
            ),
            None,
        )

        async def report_recovery_status(_state: ConnectionState) -> None:
            if recovery_warning is None:
                await self.endpoint.remove_status((_RECOVERY_STATUS_ID,))
            else:
                await self.endpoint.send_status(
                    StatusLevel.WARNING,
                    recovery_warning,
                    status_id=_RECOVERY_STATUS_ID,
                )

        self.endpoint.on_connect(report_recovery_status)

    @classmethod
    async def create(
        cls,
        files: tuple[Path, ...],
        *,
        message_filter: MessageFilterOptions,
        transform_config: PlaybackTransformConfig,
        speed: float,
        loop: bool,
    ) -> RecordingSession:
        recording_paths = tuple(
            Path(path) for path in expand_bag_paths([str(path) for path in files])
        )
        recordings = await asyncio.to_thread(_open_recordings, recording_paths)
        try:
            prepared = await asyncio.to_thread(
                prepare_playback,
                [str(path) for path in recording_paths],
                message_filter,
                recordings=recordings,
            )
            transform_plan = create_playback_transform_plan(transform_config, prepared.channels)
            output_channels = (
                prepared.channels if transform_plan is None else transform_plan.channels
            )
            timeline_start_ns = max(
                prepared.recording_start_ns,
                prepared.resolved_filter.start_time_ns,
            )
            timeline_end_ns = min(
                prepared.recording_end_ns,
                prepared.resolved_filter.end_time_ns,
            )
            supports_playback_controls = all(recording.supports_reverse for recording in recordings)
            endpoint = WebSocketBridgeEndpoint(
                name=f"pymcap-cli: {', '.join(path.name for path in files)}",
                capabilities=["time"],
                supported_encodings=sorted(
                    {channel.message_encoding for channel in output_channels}
                ),
                metadata={"source": "pymcap-cli"},
                playback_time_range=(
                    (timeline_start_ns, timeline_end_ns) if supports_playback_controls else None
                ),
            )
            sink = BridgeServerPlaybackSink(
                "127.0.0.1",
                0,
                endpoint=endpoint,
                url="/ws",
            )
            await sink.start(output_channels)
            session = cls(
                files,
                prepared,
                transform_plan,
                endpoint,
                sink,
                speed=speed,
                loop=loop if supports_playback_controls else False,
                recordings=recordings,
            )
            session.play()
            if supports_playback_controls:
                session.broadcast_playback_state()
        except BaseException:
            for recording in recordings:
                recording.close()
            raise
        return session

    def play(self) -> None:
        if self._task is not None and not self._task.done():
            self.controller.play()
            return
        self.controller = PlaybackController(is_looping=self.loop, speed=self.speed)
        self.stats = PlaybackStats(playhead_ns=self._start_time_ns)
        self._task = asyncio.create_task(self._run())

    def pause(self) -> None:
        if self._task is not None and not self._task.done():
            self.controller.pause()

    def broadcast_playback_state(self) -> None:
        """Notify Foxglove after a playback state change outside a client request."""
        if not self.supports_playback_controls:
            return
        self.endpoint.broadcast_playback_state(self._foxglove_playback_state(did_seek=False))

    def _handle_timeline_started(self) -> None:
        self.stats.state = "Playing"
        self.broadcast_playback_state()

    def set_speed(self, speed: float) -> None:
        if not math.isfinite(speed) or speed <= 0:
            raise ValueError("speed must be finite and positive")
        self.speed = speed
        self.controller.set_speed(speed)

    async def handle_playback_control(
        self,
        request: PlaybackControlRequest,
    ) -> FoxglovePlaybackState:
        """Apply one Foxglove playback request to this session."""
        if not self.supports_playback_controls:
            raise ValueError("Playback controls require indexes for every selected recording")
        async with self._control_lock:
            should_play = request.playback_command is PlaybackCommand.PLAY
            speed_restart_time_ns: int | None = None
            if request.playback_speed > 0:
                if request.playback_speed != self.speed:
                    speed_restart_time_ns = self._foxglove_playback_state(
                        did_seek=False
                    ).current_time
                self.set_speed(request.playback_speed)
            elif should_play or request.playback_speed != 0:
                raise ValueError("playback speed must be finite and positive while playing")
            if request.seek_time is not None:
                await self._seek_to_timestamp(request.seek_time, should_play=should_play)
            elif speed_restart_time_ns is not None:
                await self._seek_to_timestamp(speed_restart_time_ns, should_play=should_play)
            elif should_play:
                self.play()
            else:
                self.pause()
            state = self._foxglove_playback_state(did_seek=request.seek_time is not None)
            if should_play and (request.seek_time is not None or speed_restart_time_ns is not None):
                return replace(state, status=PlaybackStatus.PLAYING)
            return state

    def _foxglove_playback_state(self, *, did_seek: bool) -> FoxglovePlaybackState:
        current_time = self.sink.current_time_ns
        if current_time is None:
            playhead_ns = self.stats.playhead_ns
            current_time = self._start_time_ns if playhead_ns is None else playhead_ns
        if self.controller.state == "Paused":
            status = PlaybackStatus.PAUSED
        elif self.stats.state == "Finished":
            status = PlaybackStatus.ENDED
        elif self.stats.state in {"Preparing", "Waiting"}:
            status = PlaybackStatus.BUFFERING
        elif self.controller.state == "Playing":
            status = PlaybackStatus.PLAYING
        else:
            status = PlaybackStatus.BUFFERING
        return FoxglovePlaybackState(
            status=status,
            current_time=current_time,
            playback_speed=self.speed,
            did_seek=did_seek,
        )

    async def _seek_to_timestamp(self, timestamp_ns: int, *, should_play: bool) -> None:
        # Foxglove's step buttons can intentionally seek past either boundary.
        timestamp_ns = min(max(timestamp_ns, self.timeline_start_ns), self.timeline_end_ns)
        self.controller.stop()
        await self._cancel_task()
        # Drop frames still queued for slow clients so the post-seek stream is
        # not preceded by stale pre-seek frames (which look like a jump back).
        self.endpoint.clear_pending_frames()
        self._start_time_ns = timestamp_ns
        self.controller = PlaybackController(
            start_paused=not should_play,
            is_looping=self.loop,
            speed=self.speed,
        )
        self.stats = PlaybackStats(
            state="Preparing" if should_play else "Paused",
            playhead_ns=self._start_time_ns,
        )
        self._snapshot_time_ns = timestamp_ns - 1 if should_play else timestamp_ns
        self._task = asyncio.create_task(self._run())

    async def _cancel_task(self) -> None:
        if self._task is None:
            return
        if not self._task.done():
            self._task.cancel()
        with suppress(asyncio.CancelledError, KeyboardInterrupt):
            await self._task

    async def wait(self) -> PlaybackStats:
        """Wait for the current playback run, following task replacement after seeks."""
        while self._task is not None:
            task = self._task
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                if not task.cancelled():
                    raise
                if self._task is task:
                    break
                continue
            if self._task is task:
                break
        return self.stats

    async def close(self) -> None:
        self.controller.stop()
        try:
            await self._cancel_task()
            await self.endpoint.close_connections()
        finally:
            for recording in self._recordings or ():
                recording.close()

    async def _run(self) -> None:
        try:
            if self.error is not None:
                await self.endpoint.remove_status((_PLAYBACK_STATUS_ID,))
                self.error = None
            snapshot_time_ns = self._snapshot_time_ns
            self._snapshot_time_ns = None
            if snapshot_time_ns is not None:
                await publish_playback_snapshot(
                    self.prepared,
                    self.sink,
                    timestamp_ns=snapshot_time_ns,
                    transform_plan=self.transform_plan,
                    recordings=self._recordings,
                )
                await self.endpoint.publish_time(self._start_time_ns)
            await self._playback_runner(
                self.prepared,
                self.sink,
                speed=self.speed,
                loop=self.loop,
                show_status=self.show_status,
                transform_plan=self.transform_plan,
                controller=self.controller,
                stats=self.stats,
                start_time_ns=self._start_time_ns,
                recordings=self._recordings,
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - expose background failures in session status
            self.error = str(exc)
            self.stats.state = "Error"
            self.controller.pause()
            await self.endpoint.send_status(
                StatusLevel.ERROR,
                f"Playback failed: {self.error}",
                status_id=_PLAYBACK_STATUS_ID,
            )
            self.broadcast_playback_state()
        else:
            if self.stats.dropped_messages:
                count = self.stats.dropped_messages
                unit = "frame" if count == 1 else "frames"
                await self.endpoint.send_status(
                    StatusLevel.WARNING,
                    f"Playback dropped {count:,} {unit} to stay synchronized",
                    status_id=_PLAYBACK_DEGRADED_STATUS_ID,
                )
                self._has_degraded_status = True
            elif self._has_degraded_status:
                await self.endpoint.remove_status((_PLAYBACK_DEGRADED_STATUS_ID,))
                self._has_degraded_status = False
            self.broadcast_playback_state()


class RecordingSessionManager:
    def __init__(
        self,
        *,
        message_filter: MessageFilterOptions,
        transform_config: PlaybackTransformConfig,
        speed: float,
        loop: bool,
    ) -> None:
        if not math.isfinite(speed) or speed <= 0:
            raise ValueError("speed must be finite and positive")
        self.message_filter = message_filter
        self.transform_config = transform_config
        self.speed = speed
        self.loop = loop
        self._sessions: set[RecordingSession] = set()
        self._lock = asyncio.Lock()

    async def create(
        self,
        files: tuple[Path, ...],
        *,
        preset: SessionPreset | None = None,
    ) -> RecordingSession:
        async with self._lock:
            session = await RecordingSession.create(
                files,
                message_filter=self.message_filter,
                transform_config=_session_transform_config(self.transform_config, preset),
                speed=self.speed,
                loop=self.loop,
            )
            self._sessions.add(session)
            return session

    @property
    def active_session_count(self) -> int:
        return len(self._sessions)

    async def remove(self, session: RecordingSession) -> None:
        async with self._lock:
            if session not in self._sessions:
                return
            self._sessions.remove(session)
        await session.close()

    async def close(self) -> None:
        async with self._lock:
            sessions = tuple(self._sessions)
            self._sessions.clear()
        await asyncio.gather(*(session.close() for session in sessions))


class RecordingLibraryServer:
    """Serve a minimal recording UI and per-connection Foxglove sessions."""

    def __init__(
        self,
        library: RecordingLibrary,
        *,
        host: str,
        port: int,
        message_filter: MessageFilterOptions,
        transform_config: PlaybackTransformConfig,
        speed: float,
        loop: bool,
    ) -> None:
        self.library = library
        self.host = host
        self.port = port
        self.manager = RecordingSessionManager(
            message_filter=message_filter,
            transform_config=transform_config,
            speed=speed,
            loop=loop,
        )
        self._server: Server | None = None

    async def start(self) -> None:
        if self._server is not None:
            raise RuntimeError("server already running")
        install_invalid_handshake_log_filter()
        self._server = await serve(
            self._handle_connection,
            self.host,
            self.port,
            subprotocols=[
                Subprotocol("foxglove.sdk.v1"),
                Subprotocol("foxglove.websocket.v1"),
            ],
            process_request=self._process_request,
            close_timeout=1,
        )
        socket = next(iter(self._server.sockets), None)
        if socket is not None:
            self.port = int(socket.getsockname()[1])

    async def serve_forever(self) -> None:
        if self._server is None:
            await self.start()
        assert self._server is not None
        await self._server.serve_forever()

    async def stop(self) -> None:
        server = self._server
        self._server = None
        if server is not None:
            server.close(close_connections=False)
        try:
            await self.manager.close()
        finally:
            if server is not None:
                await server.wait_closed()

    async def _handle_connection(self, websocket: ServerConnection) -> None:
        request = websocket.request
        if request is None:
            await websocket.close(code=1008, reason="Missing request")
            return
        parsed = urlsplit(request.path)
        if not _is_websocket_path(parsed.path):
            await websocket.close(code=1008, reason="Unknown WebSocket path")
            return
        try:
            request = self._resolve_query(parsed.query)
            session = await self.manager.create(request.files, preset=request.preset)
        except ImportError as exc:
            missing = exc.name or str(exc)
            await websocket.close(
                code=1008,
                reason=(
                    "Playback preset dependencies are missing; install "
                    f"pymcap-cli[bridge-codecs] ({missing})"
                )[:120],
            )
            return
        except (OSError, PlaybackError, ValueError) as exc:
            await websocket.close(code=1008, reason=str(exc)[:120])
            return
        try:
            await session.endpoint.handle_connection(websocket)
        finally:
            await self.manager.remove(session)

    async def _process_request(
        self,
        _connection: ServerConnection,
        request: Request,
    ) -> Response | None:
        parsed = urlsplit(request.path)
        if _is_websocket_path(parsed.path):
            return None

        try:
            if parsed.path == "/":
                return _response(200, "text/html; charset=utf-8", _INDEX_HTML)
            if parsed.path == "/style.css":
                return _response(200, "text/css; charset=utf-8", _STYLE_CSS)
            if parsed.path == "/app.js":
                return _response(200, "text/javascript; charset=utf-8", _APP_JS)
            if parsed.path == "/favicon.ico":
                return _response(204, "image/x-icon", "")
            if parsed.path == "/api/recordings":
                recordings = [
                    {"path": entry.path, "sizeBytes": entry.size_bytes}
                    for entry in self.library.recordings()
                ]
                return _json_response(200, {"recordings": recordings})
            if parsed.path == "/api/recordings/details":
                details = await asyncio.to_thread(self.library.recording_details)
                return _json_response(
                    200,
                    {
                        "details": {
                            path: None if value is None else value.to_json()
                            for path, value in details.items()
                        }
                    },
                )
        except (OSError, PlaybackError, ValueError) as exc:
            return _json_response(400, {"error": str(exc)})
        return _json_response(404, {"error": "not found"})

    def _resolve_query(self, query_string: str) -> RecordingRequest:
        query = parse_qs(query_string, keep_blank_values=True)
        unknown = sorted(query.keys() - {"file", "preset"})
        if unknown:
            raise ValueError(f"Unknown WebSocket query parameter: {unknown[0]}")
        return RecordingRequest(
            files=self.library.resolve(query.get("file", [])),
            preset=_parse_session_preset(query.get("preset", [])),
        )


def _parse_session_preset(values: list[str]) -> SessionPreset | None:
    if not values:
        return None
    if len(values) > 1:
        raise ValueError("preset may be provided at most once")
    match values[0]:
        case "none":
            return "none"
        case "compress":
            return "compress"
        case "decompress":
            return "decompress"
        case "fast":
            return "fast"
        case "low":
            return "low"
        case value:
            raise ValueError(f"Unknown playback preset: {value}")


def _session_transform_config(
    default: PlaybackTransformConfig,
    preset: SessionPreset | None,
) -> PlaybackTransformConfig:
    if preset is None:
        return default
    if preset == "none":
        return None
    return create_playback_preset_config(preset, adaptive_quality=True)


def _is_websocket_path(path: str) -> bool:
    return path == "/ws" or path.startswith("/ws/")


def _response(status: int, content_type: str, body: str) -> Response:
    payload = body.encode()
    headers = Headers()
    headers["Content-Type"] = content_type
    headers["Content-Length"] = str(len(payload))
    headers["Cache-Control"] = "no-store"
    return Response(status, HTTPStatus(status).phrase, headers, payload)


def _json_response(status: int, body: Mapping[str, JsonValue]) -> Response:
    return _response(status, "application/json; charset=utf-8", json.dumps(body))


def _read_files(recording: str, files: dict[str, Path]) -> tuple[RecordingFile, ...]:
    found: list[RecordingFile] = []
    for logical_path, file in files.items():
        if file.suffix.lower() != ".mcap":
            continue  # the target of a link
        with suppress(OSError):  # deleted meanwhile, or a link to itself
            stats = file.stat()
            if stat.S_ISREG(stats.st_mode):
                found.append(
                    RecordingFile(
                        recording, logical_path, str(file), stats.st_size, stats.st_mtime_ns
                    )
                )
    return tuple(found)


def _logical_path(path: str, prefix: str) -> str:
    return path[len(prefix) :].replace(os.sep, "/")


def _natural_path_key(value: str) -> tuple[tuple[tuple[int, str, int], ...], str]:
    parts = tuple(
        (1, "", int(part)) if part.isdigit() else (0, part.casefold(), 0)
        for part in re.split(r"(\d+)", value)
        if part
    )
    return parts, value.casefold()


def _read_recording_details(files: list[Path]) -> RecordingDetails | None:
    starts: list[int] = []
    ends: list[int] = []
    message_count = 0
    topics: set[str] = set()
    for file in files:
        with McapFile.open(file) as recording:
            summary = recording.summary
            if summary is None or summary.statistics is None:
                return None
            statistics = summary.statistics
            message_count += statistics.message_count
            topics.update(channel.topic for channel in summary.channels.values())
            if statistics.message_count:
                starts.append(statistics.message_start_time)
                ends.append(statistics.message_end_time)
    if not starts:
        return RecordingDetails(
            start_time_ns=0,
            end_time_ns=0,
            duration_ns=0,
            message_count=0,
            channel_count=len(topics),
        )
    start_time_ns = min(starts)
    end_time_ns = max(ends)
    return RecordingDetails(
        start_time_ns=start_time_ns,
        end_time_ns=end_time_ns,
        duration_ns=end_time_ns - start_time_ns,
        message_count=message_count,
        channel_count=len(topics),
    )
