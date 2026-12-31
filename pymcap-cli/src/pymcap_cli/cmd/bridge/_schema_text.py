"""Schemas as the Foxglove WebSocket protocol sends them: text, with binary ones as base64."""

from __future__ import annotations

import base64
import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from robo_ws_bridge.ws_types import ChannelInfo

logger = logging.getLogger(__name__)

_BINARY_SCHEMA_ENCODINGS = frozenset({"protobuf", "flatbuffer", "capnproto"})


def schema_data_to_text(schema_encoding: str, data: bytes) -> str:
    """Raises ``UnicodeDecodeError`` when the data of a text encoding isn't UTF-8."""
    if schema_encoding in _BINARY_SCHEMA_ENCODINGS:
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
