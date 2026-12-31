from __future__ import annotations

import io

import pytest
from pymcap_cli.cmd.bridge._proxy_runtime import schema_from_channel
from pymcap_cli.cmd.bridge._schema_text import channel_to_schema_data, schema_data_to_text
from pymcap_cli.cmd.bridge._shared import channel_to_schema
from pymcap_cli.cmd.bridge.record import BridgeRecorder, TopicSelector
from robo_ws_bridge.ws_types import ChannelInfo
from small_mcap import McapWriter, get_summary


def _channel(message_encoding: str, schema_encoding: str | None, schema: str) -> ChannelInfo:
    channel = ChannelInfo(
        id=1, topic="/gps", encoding=message_encoding, schemaName="gps.Fix", schema=schema
    )
    if schema_encoding is not None:
        channel["schemaEncoding"] = schema_encoding
    return channel


@pytest.mark.parametrize(
    ("message_encoding", "schema_encoding", "text", "data"),
    [
        ("protobuf", "protobuf", "Cv8A", b"\x0a\xff\x00"),
        ("protobuf", None, "Cv8A", b"\x0a\xff\x00"),
        ("flatbuffer", "flatbuffer", "Cv8A", b"\x0a\xff\x00"),
        ("capnproto", "capnproto", "Cv8A", b"\x0a\xff\x00"),
        ("cdr", "ros2msg", "string data", b"string data"),
        # Valid base64, but the encoding is text.
        ("cdr", "ros2msg", "Cv8A", b"Cv8A"),
    ],
)
def test_channel_to_schema_data(
    message_encoding: str, schema_encoding: str | None, text: str, data: bytes
) -> None:
    channel = _channel(message_encoding, schema_encoding, text)

    assert channel_to_schema_data(channel) == data
    for schema in (channel_to_schema(channel), schema_from_channel(channel)):
        assert schema.data == data
        assert schema.encoding == (schema_encoding or message_encoding)
    assert schema_data_to_text(schema_encoding or message_encoding, data) == text


@pytest.mark.parametrize(
    ("schema_encoding", "stored"),
    [
        ("protobuf", b"Cv8BCh8="),
        ("flatbuffer", b"IAAAAEJGQlM="),
        ("capnproto", b"AAAAAOkAAAA="),
    ],
)
def test_schema_data_to_text_keeps_base64_that_old_recordings_stored(
    schema_encoding: str, stored: bytes
) -> None:
    assert schema_data_to_text(schema_encoding, stored) == stored.decode("ascii")


def test_channel_to_schema_keeps_a_missing_text_encoding() -> None:
    channel = _channel("cdr", None, "string data")

    assert channel_to_schema(channel).encoding == ""
    assert schema_from_channel(channel).encoding == "ros2msg"


@pytest.mark.parametrize(
    ("text", "data"), [("not base64!", b"not base64!"), ("\u00e9", b"\xc3\xa9")]
)
def test_channel_to_schema_data_warns_about_invalid_base64(
    caplog: pytest.LogCaptureFixture, text: str, data: bytes
) -> None:
    channel = _channel("protobuf", "protobuf", text)

    assert channel_to_schema_data(channel) == data
    assert "The protobuf schema of /gps is not base64" in caplog.text


@pytest.mark.parametrize("schema_encoding", ["protobuf", None])
def test_bridge_recorder_stores_binary_schema_bytes(schema_encoding: str | None) -> None:
    output = io.BytesIO()
    writer = McapWriter(output)
    writer.start(profile="", library="test")
    recorder = BridgeRecorder(writer=writer, selector=TopicSelector())

    recorder.on_message(_channel("protobuf", schema_encoding, "Cv8A"), 1, b"\x01")
    recorder.on_message(_channel("protobuf", schema_encoding, "Cv8A"), 2, b"\x02")
    writer.finish()

    output.seek(0)
    summary = get_summary(output)
    assert summary is not None
    assert [(schema.encoding, schema.data) for schema in summary.schemas.values()] == [
        ("protobuf", b"\x0a\xff\x00")
    ]
    assert len(summary.channels) == 1
