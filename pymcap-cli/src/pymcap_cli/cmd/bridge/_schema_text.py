"""Schemas as the Foxglove WebSocket protocol sends them: text, with binary ones as base64."""

from __future__ import annotations

import base64
import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from robo_ws_bridge.ws_types import ChannelInfo

logger = logging.getLogger(__name__)

_BINARY_SCHEMA_ENCODINGS = frozenset({"protobuf", "flatbuffer", "capnproto"})


def _is_base64(data: bytes) -> bool:
    try:
        base64.b64decode(data, validate=True)
    except ValueError:
        return False
    return True


def schema_data_to_text(schema_encoding: str, data: bytes) -> str:
    """Raises ``UnicodeDecodeError`` when the data of a text encoding isn't UTF-8."""
    # Up to 0.37.0, `bridge record` stored the base64 text itself. A real binary schema always
    # has bytes that base64 doesn't use: a leading newline in protobuf, zeros in the others.
    if schema_encoding in _BINARY_SCHEMA_ENCODINGS and not _is_base64(data):
        return base64.b64encode(data).decode("ascii")
    return data.decode("utf-8")


def channel_to_schema_encoding(channel: ChannelInfo, default: str = "") -> str:
    """The schema encoding, which a server may leave out when the message encoding implies it."""
    message_encoding = channel["encoding"]
    if not channel.get("schemaEncoding") and message_encoding in _BINARY_SCHEMA_ENCODINGS:
        return message_encoding
    return channel.get("schemaEncoding", default)


def channel_to_schema_data(channel: ChannelInfo) -> bytes:
    text = channel.get("schema", "")
    encoding = channel_to_schema_encoding(channel)
    if encoding in _BINARY_SCHEMA_ENCODINGS:
        try:
            return base64.b64decode(text, validate=True)
        except ValueError:
            logger.warning(f"The {encoding} schema of {channel['topic']} is not base64")
    return text.encode("utf-8")
