"""Tests for private Rust buffer, varint, and field-metadata primitives."""

from __future__ import annotations

import struct

import numpy as np
import pureini
import pytest
from pureini._pureini import (
    BufferView,
    EncodingInfo,
    EncodingOptions,
    FieldType,
    PointField,
    build_field_metadata,
    decode,
    decode_string,
    decode_varint,
    encode,
    encode_string,
    encode_varint64_to_buffer,
)

# ---------------------------------------------------------------------------
# BufferView
# ---------------------------------------------------------------------------


class TestBufferView:
    def test_init_from_bytes(self):
        buf = BufferView(b"hello")
        assert buf.size() == 5
        assert not buf.empty()

    def test_init_from_bytearray(self):
        buf = BufferView(bytearray(10))
        assert buf.size() == 10

    def test_trim_front(self):
        buf = BufferView(b"hello world")
        buf.trim_front(6)
        assert buf.size() == 5
        assert bytes(buf.data) == b"world"

    def test_trim_front_overflow(self):
        buf = BufferView(b"hi")
        with pytest.raises(RuntimeError, match="Cannot trim"):
            buf.trim_front(5)

    def test_read_bytes(self):
        buf = BufferView(b"hello world")
        result = buf.read_bytes(5)
        assert result == b"hello"
        assert buf.size() == 6

    def test_read_bytes_overflow(self):
        buf = BufferView(b"hi")
        with pytest.raises(RuntimeError, match="Cannot read"):
            buf.read_bytes(5)

    def test_write_bytes(self):
        data = bytearray(10)
        buf = BufferView(data)
        buf.write_bytes(b"AB")
        assert data[:2] == b"AB"
        assert buf.size() == 8

    def test_write_bytes_overflow(self):
        data = bytearray(2)
        buf = BufferView(data)
        with pytest.raises(RuntimeError, match="Cannot write"):
            buf.write_bytes(b"hello")

    def test_empty(self):
        buf = BufferView(b"")
        assert buf.empty()

    def test_data_property(self):
        buf = BufferView(b"abcdef")
        buf.trim_front(3)
        assert bytes(buf.data) == b"def"


# ---------------------------------------------------------------------------
# Varint encode/decode roundtrip
# ---------------------------------------------------------------------------


class TestVarintRoundtrip:
    @staticmethod
    def _encode(value: int) -> bytes:
        buffer = bytearray(10)
        size = encode_varint64_to_buffer(value, memoryview(buffer))
        return bytes(buffer[:size])

    @pytest.mark.parametrize("value", [0, 1, -1, 127, -128, 1000, -1000, 2**31, -(2**31)])
    def test_roundtrip(self, value: int):
        encoded = self._encode(value)
        decoded, consumed = decode_varint(encoded, 0)
        assert decoded == value
        assert consumed == len(encoded)

    def test_zero(self):
        encoded = self._encode(0)
        decoded, _ = decode_varint(encoded, 0)
        assert decoded == 0

    def test_large_positive(self):
        value = 2**30  # within safe zigzag range
        encoded = self._encode(value)
        decoded, _ = decode_varint(encoded, 0)
        assert decoded == value

    def test_large_negative(self):
        value = -(2**30)
        encoded = self._encode(value)
        decoded, _ = decode_varint(encoded, 0)
        assert decoded == value

    def test_unrepresentable_minimum_is_rejected(self):
        with pytest.raises(ValueError, match="cannot represent"):
            self._encode(-(2**63))

    def test_chunk_boundary_int64_delta_validation_resets_previous(self):
        n = 32769
        info = pureini.EncodingInfo(
            fields=[pureini.PointField("t", 0, pureini.FieldType.INT64)],
            width=n,
            height=1,
            point_step=8,
            version=5,
            encoding_opt=pureini.EncodingOptions.LOSSLESS,
            compression_opt=pureini.CompressionOption.NONE,
        )
        # Valid at chunk 1 start (previous resets to 0 -> delta is i64::MIN + 1)
        raw_valid = struct.pack(f"<{n}q", *([0] * 32767 + [1, -(1 << 63) + 1]))
        encoded = pureini.PointcloudEncoder(info).encode(raw_valid)
        decoded, _ = pureini.PointcloudDecoder().decode(encoded)
        assert decoded == raw_valid

        # Invalid at chunk 1 start (previous resets to 0 -> delta is i64::MIN)
        raw_invalid = struct.pack(f"<{n}q", *([0] * 32767 + [1, -(1 << 63)]))
        with pytest.raises(RuntimeError, match="cannot represent"):
            pureini.PointcloudEncoder(info).encode(raw_invalid)

    @pytest.mark.parametrize("version", [3, 5])
    def test_lossy_int64_minimum_at_chunk_start(self, version: int):
        n = 32769
        info = pureini.EncodingInfo(
            fields=[pureini.PointField("t", 0, pureini.FieldType.INT64)],
            width=n,
            height=1,
            point_step=8,
            version=version,
            encoding_opt=pureini.EncodingOptions.LOSSY,
            compression_opt=pureini.CompressionOption.NONE,
        )
        raw = struct.pack(f"<{n}q", *([1, 2] * 16384 + [-(1 << 63)]))
        encoder = pureini.PointcloudEncoder(info)
        if version == 5:
            # Alternating values select the palette, which stores raw integers.
            decoded, _ = pureini.PointcloudDecoder().decode(encoder.encode(raw))
            assert decoded == raw
        else:
            with pytest.raises(RuntimeError, match="cannot represent"):
                encoder.encode(raw)

    @pytest.mark.parametrize("version", [5, 6])
    def test_lossy_adaptive_delta_rejects_int64_minimum_at_chunk_start(self, version: int):
        n = 32769
        info = pureini.EncodingInfo(
            fields=[pureini.PointField("t", 0, pureini.FieldType.INT64)],
            width=n,
            height=1,
            point_step=8,
            version=version,
            encoding_opt=pureini.EncodingOptions.LOSSY,
            compression_opt=pureini.CompressionOption.NONE,
        )
        # A steady ramp selects a delta mode, whose first value is its own delta.
        raw = struct.pack(f"<{n}q", *range(32768), -(1 << 63))
        with pytest.raises(RuntimeError, match="cannot represent"):
            pureini.PointcloudEncoder(info).encode(raw)

    def test_v6_keeps_palette_when_delta_cannot_represent_int64_minimum(self):
        # The deltas compress better than the palette here, but the first one is -2**63.
        order = [0, 7, 2, 15, 6, 1, 9, 4, 12, 3, 11, 5, 14, 8, 13, 10]
        values = [-(1 << 63) + step for step in order] * 256
        info = pureini.EncodingInfo(
            fields=[
                *(
                    pureini.PointField(name, 4 * axis, pureini.FieldType.FLOAT32, 0.001)
                    for axis, name in enumerate("xyz")
                ),
                pureini.PointField("t", 12, pureini.FieldType.INT64),
            ],
            width=len(values),
            height=1,
            point_step=20,
            version=6,
            encoding_opt=pureini.EncodingOptions.LOSSY,
            compression_opt=pureini.CompressionOption.ZSTD,
        )
        raw = b"".join(struct.pack("<3fq", 0.0, 0.0, 0.0, value) for value in values)
        decoded, _ = pureini.PointcloudDecoder().decode(pureini.PointcloudEncoder(info).encode(raw))
        assert decoded == raw

    def test_single_byte_values(self):
        # Small values should encode to few bytes
        encoded = self._encode(0)
        assert len(encoded) == 1

    def test_multi_byte_values(self):
        encoded = self._encode(10000)
        assert len(encoded) > 1


# ---------------------------------------------------------------------------
# Encode/decode primitives
# ---------------------------------------------------------------------------


class TestEncodeDecodePrimitive:
    def test_float32_roundtrip(self):
        data = bytearray(4)
        buf = BufferView(data)
        encode(3.14, buf, "f")
        buf2 = BufferView(data)
        result = decode(buf2, "f")
        assert abs(result - 3.14) < 1e-5

    def test_uint32_roundtrip(self):
        data = bytearray(4)
        buf = BufferView(data)
        encode(42, buf, "I")
        buf2 = BufferView(data)
        result = decode(buf2, "I")
        assert result == 42

    def test_int64_roundtrip(self):
        data = bytearray(8)
        buf = BufferView(data)
        encode(-999, buf, "q")
        buf2 = BufferView(data)
        result = decode(buf2, "q")
        assert result == -999


# ---------------------------------------------------------------------------
# String encode/decode
# ---------------------------------------------------------------------------


class TestStringEncoding:
    def test_roundtrip(self):
        data = bytearray(100)
        buf = BufferView(data)
        encode_string("hello", buf)
        buf2 = BufferView(data)
        result = decode_string(buf2)
        assert result == "hello"

    def test_empty_string(self):
        data = bytearray(10)
        buf = BufferView(data)
        encode_string("", buf)
        buf2 = BufferView(data)
        result = decode_string(buf2)
        assert result == ""

    def test_unicode(self):
        data = bytearray(100)
        buf = BufferView(data)
        encode_string("hello 🌍", buf)
        buf2 = BufferView(data)
        result = decode_string(buf2)
        assert result == "hello 🌍"


# ---------------------------------------------------------------------------
# build_field_metadata
# ---------------------------------------------------------------------------


class TestBuildFieldMetadata:
    def test_basic_float32_fields(self):
        info = EncodingInfo(
            fields=[
                PointField(name="x", offset=0, type=FieldType.FLOAT32),
                PointField(name="y", offset=4, type=FieldType.FLOAT32),
                PointField(name="z", offset=8, type=FieldType.FLOAT32),
            ],
            width=10,
            height=1,
            point_step=12,
            encoding_opt=EncodingOptions.NONE,
        )
        offsets, types, resolutions = build_field_metadata(info)
        assert len(offsets) == 3
        np.testing.assert_array_equal(offsets, [0, 4, 8])
        np.testing.assert_array_equal(types, [int(FieldType.FLOAT32)] * 3)
        # FLOAT32 without resolution -> -1.0 sentinel
        np.testing.assert_array_equal(resolutions, [-1.0, -1.0, -1.0])

    def test_lossy_with_resolution(self):
        info = EncodingInfo(
            fields=[
                PointField(name="x", offset=0, type=FieldType.FLOAT32, resolution=0.01),
            ],
            width=10,
            height=1,
            point_step=4,
            encoding_opt=EncodingOptions.LOSSY,
        )
        _, _, resolutions = build_field_metadata(info)
        assert resolutions[0] == pytest.approx(0.01)

    def test_float64_gets_xor(self):
        info = EncodingInfo(
            fields=[
                PointField(name="t", offset=0, type=FieldType.FLOAT64),
            ],
            width=10,
            height=1,
            point_step=8,
            encoding_opt=EncodingOptions.NONE,
        )
        _, _, resolutions = build_field_metadata(info)
        assert resolutions[0] == 0.0  # XOR lossless sentinel

    def test_int_types_get_zero_resolution(self):
        info = EncodingInfo(
            fields=[
                PointField(name="intensity", offset=0, type=FieldType.UINT8),
                PointField(name="ring", offset=1, type=FieldType.UINT16),
            ],
            width=10,
            height=1,
            point_step=3,
            encoding_opt=EncodingOptions.NONE,
        )
        _, _, resolutions = build_field_metadata(info)
        np.testing.assert_array_equal(resolutions, [0.0, 0.0])
