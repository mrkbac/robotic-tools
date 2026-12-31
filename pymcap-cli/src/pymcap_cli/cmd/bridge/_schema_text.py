"""Schemas as the Foxglove WebSocket protocol sends them: text, with binary ones as base64."""

from __future__ import annotations

import base64
import binascii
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


def channel_to_schema_data(channel: ChannelInfo) -> bytes:
    text = channel.get("schema", "")
    # Without a schema encoding, the message encoding stands for both.
    encoding = channel.get("schemaEncoding") or channel["encoding"]
    if encoding in _BINARY_SCHEMA_ENCODINGS:
        try:
            return base64.b64decode(text, validate=True)
        except binascii.Error:
            logger.warning(f"The {encoding} schema of {channel['topic']} is not base64")
    return text.encode("utf-8")
