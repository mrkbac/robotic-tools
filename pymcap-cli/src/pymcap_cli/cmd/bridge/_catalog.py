"""Lichtblick/Digitalis v1 ``catalog.json`` with ranged MCAP downloads."""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
import socket
import threading
from functools import partial
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import groupby
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, cast
from urllib.parse import quote, unquote, urlsplit

from pymcap_cli.cmd.bridge._catalog_index import CatalogIndex
from pymcap_cli.cmd.bridge._catalog_previews import read_preview
from pymcap_cli.cmd.bridge._shared import create_digitalis_url

if TYPE_CHECKING:
    from socketserver import BaseServer

    from pymcap_cli.cmd.bridge._library import RecordingLibrary
    from pymcap_cli.index.derived import JsonValue, TopicSchema

_FILES_PREFIX = "/files/"
_DETAILS_PREFIX = "/details/"
_CHUNK_SIZE = 1 << 20
_RANGE_RE = re.compile(r"bytes=(\d*)-(\d*)")
_PREVIEW_RE = re.compile(r"/previews/([0-9a-f]{32})/(\d{1,4})/(\d/\d{1,4}\.jpg)")


def create_catalog(library: RecordingLibrary, index: CatalogIndex) -> dict[str, JsonValue]:
    """Build a v1 catalog of every recording in ``library``.

    Every client loads all of it, so it has only what the list, its search and the map need;
    ``details`` leads to the rest of a recording. Recordings that aren't indexed yet are listed
    with their basic fields, and ``indexing`` tells how far the index is.
    """
    files = library.files()
    indexed, progress = index.read(files)

    topic_sets: dict[tuple[TopicSchema, ...], int] = {}
    numbers: dict[int, int] = {}  # by object, because comparing long sets takes a while
    recordings: list[JsonValue] = []
    for path, group in groupby(files, key=lambda file: file.recording):
        parts = list(group)
        *directories, name = path.split("/")
        # A recorder has just created an empty one, or lost power. Digitalis can't open it.
        readable = [part for part in parts if part.size_bytes] or parts[:1]
        urls: list[JsonValue] = [_FILES_PREFIX[1:] + quote(part.path) for part in readable]
        # A Digitalis that doesn't know "urls" opens the first file.
        source: dict[str, JsonValue] = {"type": "remote-file", "url": urls[0]}
        if len(urls) > 1:
            source["urls"] = urls
        recording: dict[str, JsonValue] = {
            "id": path,
            "name": PurePosixPath(name).stem if parts[0].path == path else name,
            "source": source,
            "size": sum(part.size_bytes for part in parts),
        }
        if directories:
            recording["dataset"] = directories[0]
        if len(directories) > 1:
            recording["session"] = "/".join(directories[1:])
        listed = indexed.get(path)
        if listed is not None:
            recording.update(cast("dict[str, JsonValue]", listed.fields))
            number = numbers.get(id(listed.topics))
            if number is None:
                number = topic_sets.setdefault(listed.topics, len(topic_sets))
                numbers[id(listed.topics)] = number
            recording["topicSet"] = number
            revision = f"?v={listed.revision}" if listed.revision else ""
            recording["details"] = _DETAILS_PREFIX[1:] + quote(path) + revision
        recordings.append(recording)
    catalog: dict[str, JsonValue] = {
        "version": 1,
        "name": library.root.name,
        "topicSets": [
            [{"name": topic.topic, "schema": topic.schema} for topic in topics]
            for topics in topic_sets
        ],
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


def _accepts_gzip(accept_encoding: str) -> bool:
    """Whether the header names gzip, and not with a quality of zero."""
    for item in accept_encoding.lower().split(","):
        encoding, _, quality = item.replace(" ", "").partition(";q=")
        if encoding == "gzip":
            return quality.strip("0.") != "" or not quality
    return False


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
            elif path.startswith(_DETAILS_PREFIX):
                self._send_details(unquote(path.removeprefix(_DETAILS_PREFIX)), send_body=send_body)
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
        tag = f'"{hashlib.blake2b(payload, digest_size=16).hexdigest()}"'
        known = self.headers.get("If-None-Match", "")
        is_known = tag in known or known.strip() == "*"
        self.send_response(HTTPStatus.NOT_MODIFIED if is_known else HTTPStatus.OK)
        self.send_header("Vary", "Accept-Encoding")
        # Weak, because it is the same for the compressed form.
        self.send_header("ETag", f"W/{tag}")
        # Browsers keep it, and ask each time whether it changed.
        self.send_header("Cache-Control", "no-cache")
        if is_known:
            self.end_headers()
            return
        if _accepts_gzip(self.headers.get("Accept-Encoding", "")):
            payload = gzip.compress(payload, compresslevel=1)
            self.send_header("Content-Encoding", "gzip")
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        if send_body:
            self.wfile.write(payload)

    def _send_details(self, recording: str, *, send_body: bool) -> None:
        details = self.index.read_details(self.library.find_recording(recording))
        if details is None:
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        self._send_json(details, send_body=send_body)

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
        found = self.library.find_file(logical_path)
        if found is None:
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        with found.open("rb") as file:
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
    """Serve ``/catalog.json`` and what it links to from a background thread.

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
