import struct
from dataclasses import dataclass

import pytest
from mcap_ros2_support_fast.decoder import DecoderFactory
from mcap_ros2_support_fast.writer import McapROS2WriteError, ROS2EncoderFactory


@dataclass
class Schema:
    id: int = 1
    name: str = "example_msgs/Value"
    encoding: str = "ros2msg"
    data: bytes = b"uint32 value"


def test_decoder_factory_rejects_unsupported_inputs() -> None:
    factory = DecoderFactory()

    assert factory.decoder_for("json", Schema()) is None
    assert factory.decoder_for("cdr", None) is None
    assert factory.decoder_for("cdr", Schema(encoding="ros1msg")) is None


def test_encoder_factory_returns_none_without_schema() -> None:
    assert ROS2EncoderFactory().encoder_for(None) is None


def test_encoder_factory_rejects_unsupported_schema() -> None:
    with pytest.raises(McapROS2WriteError, match='encoding "ros1msg"'):
        ROS2EncoderFactory().encoder_for(Schema(encoding="ros1msg"))


def test_decoder_factory_isolates_cache_entries_with_same_schema_id() -> None:
    factory = DecoderFactory()
    str_schema = Schema(id=1, name="std_msgs/msg/String", encoding="ros2msg", data=b"string data\n")
    int_schema = Schema(id=1, name="std_msgs/msg/Int32", encoding="ros2msg", data=b"int32 data\n")

    d1 = factory.decoder_for("cdr", str_schema)
    d2 = factory.decoder_for("cdr", int_schema)
    assert d1 is not None
    assert d2 is not None
    assert d1 is not d2
    assert d2(b"\x00\x01\x00\x00" + struct.pack("<i", 42)).data == 42


def test_empty_complex_array_resets_alignment_before_following_float64() -> None:
    schema = Schema(
        id=1,
        name="pkg/msg/Outer",
        encoding="ros2msg",
        data=b"Inner[] items\nfloat64 after\n===\nMSG: pkg/Inner\nfloat64 x\n",
    )
    valid_cdr = (
        b"\x00\x01\x00\x00" + struct.pack("<I", 0) + b"\x00\x00\x00\x00" + struct.pack("<d", 3.14)
    )

    decoder = DecoderFactory().decoder_for("cdr", schema)
    encoder = ROS2EncoderFactory().encoder_for(schema)
    assert decoder is not None
    assert encoder is not None

    decoded = decoder(valid_cdr)
    assert decoded.items == []
    assert decoded.after == pytest.approx(3.14)
    assert encoder({"items": [], "after": 3.14}) == valid_cdr
