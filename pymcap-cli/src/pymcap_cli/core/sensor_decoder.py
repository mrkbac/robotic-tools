"""Decode camera images and GPS fixes from any common message encoding.

Only the handful of standard schemas below are supported, so ROS 1 needs no message
definition parser and protobuf no runtime: their layouts are flat enough to read directly.
"""

from __future__ import annotations

import base64
import re
import struct
from dataclasses import dataclass
from enum import Enum, auto
from typing import TYPE_CHECKING, Protocol, TypeAlias, cast

from mcap_ros2_support_fast.decoder import DecoderFactory as Ros2DecoderFactory
from small_mcap import JSONDecoderFactory

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from small_mcap import Schema


class SensorKind(Enum):
    FIX = auto()
    COMPRESSED_IMAGE = auto()
    VIDEO = auto()
    RAW_IMAGE = auto()


@dataclass(frozen=True, slots=True)
class GeoFix:
    latitude: float
    longitude: float
    status: int | None
    """``NavSatStatus.status``; None for schemas without one."""


@dataclass(frozen=True, slots=True)
class CompressedImage:
    data: bytes
    format: str


@dataclass(frozen=True, slots=True)
class VideoPacket:
    data: bytes
    format: str


@dataclass(frozen=True, slots=True)
class RawImage:
    width: int
    height: int
    encoding: str
    step: int
    data: bytes


CameraImage: TypeAlias = CompressedImage | VideoPacket | RawImage
SensorMessage: TypeAlias = GeoFix | CameraImage

_Fields: TypeAlias = "Mapping[str, int | float | bytes]"

_KIND_BY_SCHEMA = {
    "sensor_msgs/NavSatFix": SensorKind.FIX,
    "sensor_msgs/CompressedImage": SensorKind.COMPRESSED_IMAGE,
    "sensor_msgs/Image": SensorKind.RAW_IMAGE,
    "foxglove/LocationFix": SensorKind.FIX,
    "foxglove/CompressedImage": SensorKind.COMPRESSED_IMAGE,
    "foxglove/CompressedVideo": SensorKind.VIDEO,
    "foxglove/RawImage": SensorKind.RAW_IMAGE,
}
_FOXGLOVE_PREFIX_RE = re.compile(r"foxglove(?:_msgs)?(?:/msg/|/|\.|::)")

# Field order up to the last field we need. ``str`` is a length followed by that many bytes,
# which covers ``string`` and ``uint8[]``; anything else is a struct format.
_ROS1_HEADER = (("seq", "I"), ("stamp", "II"), ("frame_id", "str"))
_ROS1_FOXGLOVE = (("timestamp", "II"), ("frame_id", "str"))
_ROS1_LAYOUTS: dict[str, tuple[tuple[str, str], ...]] = {
    "sensor_msgs/NavSatFix": (
        *_ROS1_HEADER,
        ("status", "b"),
        ("service", "H"),
        ("latitude", "d"),
        ("longitude", "d"),
    ),
    "sensor_msgs/CompressedImage": (*_ROS1_HEADER, ("format", "str"), ("data", "str")),
    "sensor_msgs/Image": (
        *_ROS1_HEADER,
        ("height", "I"),
        ("width", "I"),
        ("encoding", "str"),
        ("is_bigendian", "B"),
        ("step", "I"),
        ("data", "str"),
    ),
    "foxglove/LocationFix": (*_ROS1_FOXGLOVE, ("latitude", "d"), ("longitude", "d")),
    "foxglove/CompressedImage": (*_ROS1_FOXGLOVE, ("data", "str"), ("format", "str")),
    "foxglove/CompressedVideo": (*_ROS1_FOXGLOVE, ("data", "str"), ("format", "str")),
    "foxglove/RawImage": (
        *_ROS1_FOXGLOVE,
        ("width", "I"),
        ("height", "I"),
        ("encoding", "str"),
        ("step", "I"),
        ("data", "str"),
    ),
}

# google.protobuf.FieldDescriptorProto.Type
_PROTO_DOUBLE = 1
_PROTO_FLOAT = 2
_PROTO_VARINT = 0
_PROTO_FIXED64 = 1
_PROTO_LENGTH_DELIMITED = 2
_PROTO_FIXED32 = 5


class _NavSatStatus(Protocol):
    status: int


class _Ros2Fix(Protocol):
    latitude: float
    longitude: float


class _Ros2NavSatFix(_Ros2Fix, Protocol):
    status: _NavSatStatus


class _Ros2Compressed(Protocol):
    data: bytes
    format: str


class _Ros2Raw(Protocol):
    width: int
    height: int
    encoding: str
    step: int
    data: bytes


def _canonical_schema_name(name: str) -> str:
    name = _FOXGLOVE_PREFIX_RE.sub("foxglove/", name, count=1)
    return name.replace("sensor_msgs/msg/", "sensor_msgs/", 1)


def sensor_kind(schema: Schema | None) -> SensorKind | None:
    """What a channel with this schema carries, or None for anything but cameras and GPS."""
    return None if schema is None else _KIND_BY_SCHEMA.get(_canonical_schema_name(schema.name))


def create_sensor_decoder(
    message_encoding: str, schema: Schema | None
) -> Callable[[bytes | memoryview], SensorMessage] | None:
    """A decoder for a camera or GPS channel, or None when its schema or encoding is unsupported.

    The decoder raises ValueError for a malformed message.
    """
    kind = sensor_kind(schema)
    if schema is None or kind is None:
        return None
    if message_encoding == "cdr":
        ros2_decoder = Ros2DecoderFactory().decoder_for(message_encoding, schema)
        if ros2_decoder is None:
            return None
        has_status = _canonical_schema_name(schema.name) == "sensor_msgs/NavSatFix"

        def decode_ros2(data: bytes | memoryview) -> SensorMessage:
            try:
                return _from_ros2(kind, ros2_decoder(data), has_status=has_status)
            except (AttributeError, IndexError, struct.error) as exc:
                raise ValueError(f"message does not match {schema.name}: {exc}") from exc

        return decode_ros2
    if message_encoding == "json":
        json_decoder = JSONDecoderFactory().decoder_for(message_encoding, schema)
        assert json_decoder is not None
        return lambda data: _from_json(kind, json_decoder(data))
    if message_encoding == "ros1":
        layout = _ROS1_LAYOUTS[_canonical_schema_name(schema.name)]
        return lambda data: _from_fields(kind, _read_ros1(bytes(data), layout))
    if message_encoding == "protobuf" and schema.encoding == "protobuf":
        fields = _protobuf_fields(schema)
        return lambda data: _from_fields(kind, _read_protobuf_message(bytes(data), fields))
    return None


def is_decodable(message_encoding: str, schema: Schema | None) -> bool:
    """Whether ``create_sensor_decoder`` gives a decoder for the channel."""
    try:
        return create_sensor_decoder(message_encoding, schema) is not None
    except ValueError:
        return False


def _from_ros2(kind: SensorKind, message: object, *, has_status: bool) -> SensorMessage:
    if kind is SensorKind.FIX:
        fix = cast("_Ros2Fix", message)
        status = cast("_Ros2NavSatFix", message).status.status if has_status else None
        return GeoFix(fix.latitude, fix.longitude, status)
    if kind is SensorKind.RAW_IMAGE:
        raw = cast("_Ros2Raw", message)
        return RawImage(raw.width, raw.height, raw.encoding, raw.step, bytes(raw.data))
    compressed = cast("_Ros2Compressed", message)
    if kind is SensorKind.VIDEO:
        return VideoPacket(bytes(compressed.data), compressed.format)
    return CompressedImage(bytes(compressed.data), compressed.format)


def _from_json(kind: SensorKind, message: object) -> SensorMessage:
    if not isinstance(message, dict):
        raise ValueError("expected a JSON object")  # noqa: TRY004 - malformed data, not a caller bug
    fields: dict[str, int | float | bytes] = {}
    for name, value in message.items():
        if name == "data" and isinstance(value, str):
            fields[name] = base64.b64decode(value)
        elif name == "status" and isinstance(value, dict):  # NavSatFix
            status = value.get("status")
            if isinstance(status, int):
                fields[name] = status
        elif isinstance(value, str):
            fields[name] = value.encode()
        elif isinstance(value, int | float):
            fields[name] = value
    if kind is SensorKind.FIX and not {"latitude", "longitude"} <= fields.keys():
        raise ValueError("a fix needs a latitude and a longitude")
    return _from_fields(kind, fields)


def _float(fields: _Fields, name: str) -> float:
    try:
        return float(fields.get(name, 0))  # protobuf leaves out zeros
    except OverflowError as exc:
        raise ValueError(f"{name} is out of range") from exc


def _int(fields: _Fields, name: str) -> int:
    try:
        return int(fields.get(name, 0))
    except OverflowError as exc:
        raise ValueError(f"{name} is out of range") from exc


def _bytes(fields: _Fields, name: str) -> bytes:
    value = fields.get(name, b"")
    if not isinstance(value, bytes):
        raise ValueError(f"{name} is not a string or byte array")  # noqa: TRY004 - malformed data
    return value


def _from_fields(kind: SensorKind, fields: _Fields) -> SensorMessage:
    if kind is SensorKind.FIX:
        status = _int(fields, "status") if "status" in fields else None
        return GeoFix(_float(fields, "latitude"), _float(fields, "longitude"), status)
    data = _bytes(fields, "data")
    if kind is SensorKind.RAW_IMAGE:
        return RawImage(
            width=_int(fields, "width"),
            height=_int(fields, "height"),
            encoding=_bytes(fields, "encoding").decode(),
            step=_int(fields, "step"),
            data=data,
        )
    image_format = _bytes(fields, "format").decode()
    if kind is SensorKind.VIDEO:
        return VideoPacket(data, image_format)
    return CompressedImage(data, image_format)


def _unpack(fmt: str, data: bytes, offset: int) -> tuple[int | float, ...]:
    try:
        return struct.unpack_from(f"<{fmt}", data, offset)
    except struct.error as exc:
        raise ValueError(f"message is truncated: {exc}") from exc


def _take(data: bytes, offset: int, length: int) -> bytes:
    if offset + length > len(data):
        raise ValueError("message is truncated")
    return data[offset : offset + length]


def _read_ros1(data: bytes, layout: tuple[tuple[str, str], ...]) -> dict[str, int | float | bytes]:
    fields: dict[str, int | float | bytes] = {}
    offset = 0
    for name, fmt in layout:
        if fmt == "str":
            length = int(_unpack("I", data, offset)[0])
            fields[name] = _take(data, offset + 4, length)
            offset += 4 + length
        else:
            fields[name] = _unpack(fmt, data, offset)[0]
            offset += struct.calcsize(f"<{fmt}")
    return fields


def _read_varint(data: bytes, offset: int) -> tuple[int, int]:
    value = 0
    for shift in range(0, 70, 7):
        byte = _take(data, offset, 1)[0]
        offset += 1
        value |= (byte & 0x7F) << shift
        if not byte & 0x80:
            return value, offset
    raise ValueError("protobuf varint is too long")


def _read_protobuf(data: bytes) -> list[tuple[int, int | bytes]]:
    """Every ``(field number, value)`` of one message; fixed-size numbers stay as bytes."""
    fields: list[tuple[int, int | bytes]] = []
    offset = 0
    while offset < len(data):
        key, offset = _read_varint(data, offset)
        wire_type = key & 7
        if wire_type == _PROTO_VARINT:
            value, offset = _read_varint(data, offset)
            fields.append((key >> 3, value))
            continue
        if wire_type == _PROTO_LENGTH_DELIMITED:
            length, offset = _read_varint(data, offset)
        elif wire_type == _PROTO_FIXED64:
            length = 8
        elif wire_type == _PROTO_FIXED32:
            length = 4
        else:
            raise ValueError(f"unsupported protobuf wire type {wire_type}")
        fields.append((key >> 3, _take(data, offset, length)))
        offset += length
    return fields


def _sub_messages(data: bytes, number: int) -> list[list[tuple[int, int | bytes]]]:
    return [
        _read_protobuf(value)
        for field_number, value in _read_protobuf(data)
        if field_number == number and isinstance(value, bytes)
    ]


@dataclass(frozen=True, slots=True)
class _ProtoField:
    name: str
    type: int


def _protobuf_fields(schema: Schema) -> dict[int, _ProtoField]:
    """Fields of the message ``schema`` names, from its serialized ``FileDescriptorSet``."""
    package_name, _, message_name = schema.name.rpartition(".")
    for file_number, file in _read_protobuf(schema.data):
        if file_number != 1 or not isinstance(file, bytes):  # FileDescriptorSet.file
            continue
        parsed = dict(_read_protobuf(file))
        if parsed.get(2, b"") != package_name.encode():  # FileDescriptorProto.package
            continue
        for number, message in _read_protobuf(file):
            if number != 4 or not isinstance(message, bytes):  # .message_type
                continue
            if dict(_read_protobuf(message)).get(1) != message_name.encode():  # .name
                continue
            fields: dict[int, _ProtoField] = {}
            for descriptor in _sub_messages(message, 2):  # DescriptorProto.field
                values = dict(descriptor)
                name, field_number, field_type = values.get(1), values.get(3), values.get(5)
                if (
                    isinstance(name, bytes)
                    and isinstance(field_number, int)
                    and isinstance(field_type, int)
                ):
                    fields[field_number] = _ProtoField(name.decode(), field_type)
            return fields
    raise ValueError(f"{schema.name} is not in its own protobuf schema")


def _read_protobuf_message(
    data: bytes, fields: dict[int, _ProtoField]
) -> dict[str, int | float | bytes]:
    message: dict[str, int | float | bytes] = {}
    for number, raw in _read_protobuf(data):
        field = fields.get(number)
        if field is None:
            continue
        value: int | float | bytes = raw
        if isinstance(raw, bytes):
            if field.type == _PROTO_DOUBLE:
                value = _unpack("d", raw, 0)[0]
            elif field.type == _PROTO_FLOAT:
                value = _unpack("f", raw, 0)[0]
            elif field.type == 7:  # fixed32
                value = _unpack("I", raw, 0)[0]
        message[field.name] = value
    return message
