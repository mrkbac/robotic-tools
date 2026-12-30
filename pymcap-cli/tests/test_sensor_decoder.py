"""Tests for decoding camera images and GPS fixes; payloads are written out by hand."""

from __future__ import annotations

import json
import struct

import pytest
from pymcap_cli.core.sensor_decoder import (
    CompressedImage,
    GeoFix,
    RawImage,
    SensorKind,
    SensorMessage,
    VideoPacket,
    create_sensor_decoder,
    sensor_kind,
)
from small_mcap import Schema


def _string(value: bytes) -> bytes:
    return struct.pack("<I", len(value)) + value


_ROS1_HEADER = struct.pack("<III", 7, 1_700_000_000, 5) + _string(b"map")
_ROS1_STAMP = struct.pack("<II", 1_700_000_000, 5) + _string(b"map")


def _delimited(number: int, value: bytes) -> bytes:
    assert len(value) < 128
    return bytes([number << 3 | 2, len(value)]) + value


def _varint_field(number: int, value: int) -> bytes:
    assert value < 128
    return bytes([number << 3, value])


def _protobuf_schema(name: str, fields: list[tuple[str, int, int]]) -> Schema:
    """A FileDescriptorSet with an unrelated file, then ``fields`` as (name, number, type)."""
    package, _, message_name = name.rpartition(".")
    message = _delimited(1, message_name.encode())
    for field_name, number, field_type in fields:
        descriptor = _delimited(1, field_name.encode()) + _varint_field(3, number)
        message += _delimited(2, descriptor + _varint_field(5, field_type))
    other = _delimited(1, b"time.proto") + _delimited(2, b"google.protobuf")
    file = _delimited(2, package.encode()) + _delimited(4, _delimited(1, b"Other"))
    return Schema(
        id=1,
        name=name,
        encoding="protobuf",
        data=_delimited(1, other) + _delimited(1, file + _delimited(4, message)),
    )


def _decode(encoding: str, schema: Schema, data: bytes) -> SensorMessage:
    decoder = create_sensor_decoder(encoding, schema)
    assert decoder is not None
    return decoder(data)


def _schema(name: str, encoding: str = "") -> Schema:
    return Schema(id=1, name=name, encoding=encoding, data=b"")


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("sensor_msgs/msg/NavSatFix", SensorKind.FIX),
        ("sensor_msgs/NavSatFix", SensorKind.FIX),
        ("foxglove.LocationFix", SensorKind.FIX),
        ("foxglove_msgs/msg/CompressedImage", SensorKind.COMPRESSED_IMAGE),
        ("foxglove_msgs/CompressedVideo", SensorKind.VIDEO),
        ("foxglove::RawImage", SensorKind.RAW_IMAGE),
        ("sensor_msgs/msg/Image", SensorKind.RAW_IMAGE),
        ("sensor_msgs/msg/PointCloud2", None),
        ("other_msgs/msg/CompressedImage", None),
    ],
)
def test_sensor_kind_names_in_every_notation(name: str, expected: SensorKind | None) -> None:
    assert sensor_kind(_schema(name)) is expected


@pytest.mark.parametrize(
    ("name", "data", "expected"),
    [
        (
            "sensor_msgs/NavSatFix",
            _ROS1_HEADER + struct.pack("<bHddd", -1, 1, 42.3, -71.1, 5.0) + bytes(73),
            GeoFix(42.3, -71.1, -1),
        ),
        (
            "sensor_msgs/CompressedImage",
            _ROS1_HEADER + _string(b"jpeg") + _string(b"\xff\xd8"),
            CompressedImage(b"\xff\xd8", "jpeg"),
        ),
        (
            "sensor_msgs/Image",
            _ROS1_HEADER
            + struct.pack("<II", 1, 2)
            + _string(b"rgb8")
            + struct.pack("<BI", 0, 6)
            + _string(b"abcdef"),
            RawImage(width=2, height=1, encoding="rgb8", step=6, data=b"abcdef"),
        ),
        (
            "foxglove_msgs/LocationFix",
            _ROS1_STAMP + struct.pack("<ddd", 42.3, -71.1, 5.0),
            GeoFix(42.3, -71.1, None),
        ),
        (
            "foxglove_msgs/CompressedVideo",
            _ROS1_STAMP + _string(b"\x00\x01") + _string(b"h264"),
            VideoPacket(b"\x00\x01", "h264"),
        ),
        (
            "foxglove_msgs/RawImage",
            _ROS1_STAMP
            + struct.pack("<II", 2, 1)
            + _string(b"rgb8")
            + struct.pack("<I", 6)
            + _string(b"abcdef"),
            RawImage(width=2, height=1, encoding="rgb8", step=6, data=b"abcdef"),
        ),
    ],
)
def test_create_sensor_decoder_ros1(name: str, data: bytes, expected: SensorMessage) -> None:
    assert _decode("ros1", _schema(name, "ros1msg"), data) == expected


def test_create_sensor_decoder_protobuf_fix() -> None:
    schema = _protobuf_schema(
        "foxglove.LocationFix", [("frame_id", 7, 9), ("latitude", 1, 1), ("longitude", 2, 1)]
    )
    data = (
        _delimited(6, _varint_field(1, 5))  # a field the schema does not mention
        + _delimited(7, b"map")
        + b"\x09"
        + struct.pack("<d", 42.3)
        + b"\x11"
        + struct.pack("<d", -71.1)
    )

    assert _decode("protobuf", schema, data) == GeoFix(42.3, -71.1, None)


def test_create_sensor_decoder_protobuf_video_takes_field_numbers_from_the_schema() -> None:
    schema = _protobuf_schema("foxglove.CompressedVideo", [("data", 3, 12), ("format", 9, 9)])
    payload = bytes(range(200))
    data = b"\x1a\xc8\x01" + payload + _delimited(9, b"h265")  # 200 as a two-byte varint

    assert _decode("protobuf", schema, data) == VideoPacket(payload, "h265")


def test_create_sensor_decoder_protobuf_raw_image() -> None:
    schema = _protobuf_schema(
        "foxglove.RawImage",
        [("width", 2, 7), ("height", 3, 7), ("encoding", 4, 9), ("step", 5, 7), ("data", 6, 12)],
    )
    data = b"\x15\x02\x00\x00\x00\x1d\x01\x00\x00\x00" + _delimited(4, b"rgb8")
    data += b"\x2d\x06\x00\x00\x00" + _delimited(6, b"abcdef")

    assert _decode("protobuf", schema, data) == RawImage(
        width=2, height=1, encoding="rgb8", step=6, data=b"abcdef"
    )


def test_create_sensor_decoder_cdr() -> None:
    schema = Schema(
        id=1,
        name="foxglove_msgs/msg/CompressedVideo",
        encoding="ros2msg",
        data=b"string frame_id\nuint8[] data\nstring format\n",
    )
    data = b"\x00\x01\x00\x00" + _string(b"map\x00") + _string(b"\x00\x00\x01\x65")
    data += _string(b"h264\x00")

    assert _decode("cdr", schema, data) == VideoPacket(b"\x00\x00\x01\x65", "h264")


@pytest.mark.parametrize(
    ("name", "message", "expected"),
    [
        (
            "sensor_msgs/msg/NavSatFix",
            {"status": {"status": -1}, "latitude": 42.3, "longitude": -71.1},
            GeoFix(42.3, -71.1, -1),
        ),
        (
            "foxglove.CompressedImage",
            {"format": "png", "data": "YWI="},
            CompressedImage(b"ab", "png"),
        ),
    ],
)
def test_create_sensor_decoder_json(
    name: str, message: dict[str, str | float | dict[str, int]], expected: SensorMessage
) -> None:
    assert _decode("json", _schema(name, "jsonschema"), json.dumps(message).encode()) == expected


@pytest.mark.parametrize(
    ("encoding", "schema", "data"),
    [
        ("ros1", _schema("sensor_msgs/NavSatFix", "ros1msg"), _ROS1_HEADER),
        ("ros1", _schema("sensor_msgs/CompressedImage", "ros1msg"), _ROS1_HEADER + b"\xff" * 4),
        ("json", _schema("foxglove.LocationFix", "jsonschema"), b"[1, 2]"),
        ("json", _schema("foxglove.LocationFix", "jsonschema"), b'{"latitude": "north"}'),
        ("json", _schema("foxglove.CompressedImage", "jsonschema"), b'{"data": 3}'),
        (
            "json",
            _schema("foxglove.LocationFix", "jsonschema"),
            b'{"latitude": 1' + b"0" * 400 + b"}",
        ),
        ("json", _schema("foxglove.RawImage", "jsonschema"), b'{"width": 1e999}'),
        ("json", _schema("foxglove.LocationFix", "jsonschema"), b'{"longitude": 13.4}'),
        (
            "json",
            _schema("foxglove.LocationFix", "jsonschema"),
            b'{"latitude": null, "longitude": 13.4}',
        ),
        (
            "cdr",
            Schema(
                id=1,
                name="foxglove_msgs/msg/LocationFix",
                encoding="ros2msg",
                data=b"float64 altitude\n",
            ),
            b"\x00\x01\x00\x00" + bytes(8),
        ),
        (
            "protobuf",
            _protobuf_schema("foxglove.CompressedImage", [("data", 2, 12)]),
            b"\x12\x05ab",
        ),
        ("protobuf", _protobuf_schema("foxglove.CompressedImage", [("data", 2, 12)]), b"\x13"),
        (
            "protobuf",
            _protobuf_schema("foxglove.CompressedImage", [("data", 2, 12)]),
            b"\xff" * 11,
        ),
        (
            "cdr",
            Schema(
                id=1,
                name="sensor_msgs/msg/CompressedImage",
                encoding="ros2msg",
                data=b"string format\nuint8[] data\n",
            ),
            b"\x00\x01\x00\x00",
        ),
    ],
)
def test_create_sensor_decoder_malformed_message_raises_value_error(
    encoding: str, schema: Schema, data: bytes
) -> None:
    decoder = create_sensor_decoder(encoding, schema)
    assert decoder is not None
    with pytest.raises(ValueError, match=r".+"):
        decoder(data)


def test_create_sensor_decoder_damaged_protobuf_schema_raises_value_error() -> None:
    with pytest.raises(ValueError, match="not in its own protobuf schema"):
        create_sensor_decoder("protobuf", _schema("foxglove.LocationFix", "protobuf"))


@pytest.mark.parametrize(
    ("encoding", "schema"),
    [
        ("cdr", None),
        ("cdr", _schema("sensor_msgs/msg/PointCloud2", "ros2msg")),
        ("cdr", _schema("sensor_msgs/msg/NavSatFix", "unknown")),
        ("flatbuffer", _schema("foxglove.LocationFix", "flatbuffer")),
        ("protobuf", _schema("foxglove.LocationFix", "unknown")),
    ],
)
def test_create_sensor_decoder_unsupported_channel_is_none(
    encoding: str, schema: Schema | None
) -> None:
    assert create_sensor_decoder(encoding, schema) is None
