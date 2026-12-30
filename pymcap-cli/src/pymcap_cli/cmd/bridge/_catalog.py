"""Lichtblick/Digitalis v1 ``catalog.json`` with ranged MCAP downloads."""

from __future__ import annotations

import gzip
import json
import os
import re
import socket
import threading
from functools import partial
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import PurePosixPath
from typing import TYPE_CHECKING
from urllib.parse import quote, unquote, urlsplit

from pymcap_cli.cmd.bridge._catalog_index import CatalogIndex, catalog_recordings
from pymcap_cli.cmd.bridge._catalog_previews import read_preview
from pymcap_cli.cmd.bridge._shared import create_digitalis_url

if TYPE_CHECKING:
    from pathlib import Path
    from socketserver import BaseServer

    from pymcap_cli.cmd.bridge._library import RecordingEntry, RecordingLibrary
    from pymcap_cli.index.derived import JsonValue

_FILES_PREFIX = "/files/"
_CHUNK_SIZE = 1 << 20
_RANGE_RE = re.compile(r"bytes=(\d*)-(\d*)")
_PREVIEW_RE = re.compile(r"/previews/([0-9a-f]{32})/(\d{1,4})/(\d/\d{1,4}\.jpg)")


def has_catalog_recordings(library: RecordingLibrary) -> bool:
    try:
        return any(True for _ in catalog_recordings(library))
    except ValueError:  # two files for the same split of a bag
        return False


def create_catalog(library: RecordingLibrary, index: CatalogIndex) -> dict[str, JsonValue]:
    """Build a v1 catalog of every single-file recording in ``library``.

    Recordings that aren't indexed yet are listed with their basic fields, and ``indexing``
    tells how far the index is.
    """
    listed: list[tuple[RecordingEntry, str]] = []
    stats: dict[str, os.stat_result] = {}
    for entry, path in catalog_recordings(library):
        try:
            stats[str(path)] = path.stat()
        except FileNotFoundError:
            continue  # deleted while serving; the other recordings are still listed
        listed.append((entry, str(path)))
    fields, progress = index.read(stats)

    recordings: list[JsonValue] = []
    for entry, path in listed:
        relative = PurePosixPath(entry.path)
        recording: dict[str, JsonValue] = {
            "id": entry.path,
            "name": relative.stem,
            "source": {"type": "remote-file", "url": _FILES_PREFIX[1:] + quote(entry.path)},
            "size": entry.size_bytes,
        }
        directories = relative.parent.parts
        if directories:
            recording["dataset"] = directories[0]
        if len(directories) > 1:
            recording["session"] = "/".join(directories[1:])
        recording.update(fields.get(path, {}))
        recordings.append(recording)
    catalog: dict[str, JsonValue] = {
        "version": 1,
        "name": library.root.name,
        "recordings": recordings,
    }
    if progress.done < progress.total:
        catalog["indexing"] = {"done": progress.done, "total": progress.total}
    return catalog


def parse_range(header: str, size: int) -> tuple[int, int] | None:
    """Return the inclusive byte range for a single-range header, or None to send everything.

    Raises ValueError when the range cannot be satisfied.
    """
    match = _RANGE_RE.fullmatch(header.strip())
    if match is None or match.group(1) == match.group(2) == "":
        return None
    first, last = match.group(1), match.group(2)
    if first == "":
        length = int(last)
        if length == 0 or size == 0:
            raise ValueError("unsatisfiable range")
        return max(size - length, 0), size - 1
    start = int(first)
    end = size - 1 if last == "" else min(int(last), size - 1)
    if last != "" and int(last) < start:
        return None
    if start >= size:
        raise ValueError("unsatisfiable range")
    return start, end


class _CatalogHandler(BaseHTTPRequestHandler):
    def __init__(
        self,
        request: socket.socket,
        client_address: tuple[str, int],
        server: BaseServer,
        *,
        library: RecordingLibrary,
        index: CatalogIndex,
    ) -> None:
        self.library = library
        self.index = index
        super().__init__(request, client_address, server)

    def log_message(self, format: str, *args: str) -> None:
        pass

    def end_headers(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header(
            "Access-Control-Expose-Headers", "Accept-Ranges, Content-Length, Content-Range"
        )
        super().end_headers()

    def do_OPTIONS(self) -> None:
        self.send_response(HTTPStatus.NO_CONTENT)
        self.send_header("Access-Control-Allow-Methods", "GET, HEAD, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Range")
        self.send_header("Access-Control-Max-Age", "86400")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_HEAD(self) -> None:
        self._handle(send_body=False)

    def do_GET(self) -> None:
        self._handle(send_body=True)

    def _handle(self, *, send_body: bool) -> None:
        path = urlsplit(self.path).path
        try:
            if path == "/":
                self._redirect_to_digitalis()
            elif path == "/catalog.json":
                self._send_json(create_catalog(self.library, self.index), send_body=send_body)
            elif preview := _PREVIEW_RE.fullmatch(path):
                fingerprint, version, name = preview.groups()
                self._send_preview(
                    read_preview(self.index.store, fingerprint, int(version), name),
                    send_body=send_body,
                )
            elif path.startswith(_FILES_PREFIX):
                self._send_file(unquote(path.removeprefix(_FILES_PREFIX)), send_body=send_body)
            else:
                self.send_error(HTTPStatus.NOT_FOUND)
        except (BrokenPipeError, ConnectionResetError):
            pass  # Digitalis aborts its initial whole-file GET once headers arrive.

    def _redirect_to_digitalis(self) -> None:
        """Open this catalog in Digitalis under the address the visitor used.

        A proxy in front, such as ``tailscale serve``, tells that address in ``X-Forwarded-*``.
        """
        host = self.headers.get("X-Forwarded-Host") or self.headers.get("Host")
        if not host:
            self.send_error(HTTPStatus.BAD_REQUEST)
            return
        scheme = "https" if self.headers.get("X-Forwarded-Proto") == "https" else "http"
        self.send_response(HTTPStatus.FOUND)
        self.send_header(
            "Location", create_digitalis_url({"catalog": f"{scheme}://{host}/catalog.json"})
        )
        self.send_header("Content-Length", "0")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()

    def _send_json(self, body: dict[str, JsonValue], *, send_body: bool) -> None:
        payload = json.dumps(body, separators=(",", ":")).encode()
        self.send_response(HTTPStatus.OK)
        self.send_header("Vary", "Accept-Encoding")
        if "gzip" in self.headers.get("Accept-Encoding", ""):
            payload = gzip.compress(payload, compresslevel=1)
            self.send_header("Content-Encoding", "gzip")
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        if send_body:
            self.wfile.write(payload)

    def _send_preview(self, payload: bytes | None, *, send_body: bool) -> None:
        if payload is None:
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "image/jpeg")
        self.send_header("Content-Length", str(len(payload)))
        # The URL has the recording's fingerprint and the format, so its content stays the same.
        self.send_header("Cache-Control", "public, max-age=31536000, immutable")
        self.end_headers()
        if send_body:
            self.wfile.write(payload)

    def _send_file(self, logical_path: str, *, send_body: bool) -> None:
        try:
            path = self.library.resolve([logical_path])[0]
        except ValueError:
            path = None
        if path is None or not path.is_file():
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        with path.open("rb") as file:
            size = os.fstat(file.fileno()).st_size
            try:
                byte_range = parse_range(self.headers.get("Range", ""), size)
            except ValueError:
                self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            start, end = (0, size - 1) if byte_range is None else byte_range
            self.send_response(HTTPStatus.OK if byte_range is None else HTTPStatus.PARTIAL_CONTENT)
            if byte_range is not None:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(end - start + 1))
            self.end_headers()
            if not send_body:
                return
            file.seek(start)
            remaining = end - start + 1
            while remaining > 0 and (chunk := file.read(min(remaining, _CHUNK_SIZE))):
                self.wfile.write(chunk)
                remaining -= len(chunk)


class CatalogServer(ThreadingHTTPServer):
    """Serve ``/catalog.json``, ``/files/<path>`` and ``/previews/...`` from a background thread.

    ``/`` redirects to the catalog in Digitalis.

    Indexing starts right away with at most ``index_cores``; ``catalog.json`` lists what is ready.
    """

    def __init__(
        self,
        library: RecordingLibrary,
        host: str,
        port: int,
        db_path: Path,
        *,
        index_cores: int,
    ) -> None:
        self.address_family = socket.AF_INET6 if ":" in host else socket.AF_INET
        self.index = CatalogIndex(library, db_path)
        super().__init__((host, port), partial(_CatalogHandler, library=library, index=self.index))
        self.port = int(self.server_address[1])
        self.index.start(index_cores)
        threading.Thread(target=self.serve_forever, daemon=True).start()

    def server_close(self) -> None:
        super().server_close()
        self.index.close()
