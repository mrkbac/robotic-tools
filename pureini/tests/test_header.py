"""Read and write the header of a cloud."""

import struct

import pytest
from pureini import (
    CompressionOption,
    EncodingInfo,
    EncodingOptions,
    FieldType,
    PointcloudDecoder,
    PointcloudEncoder,
    PointField,
)


def create_v2_header(info: EncodingInfo) -> bytes:
    """The binary header of version 2, which pureini reads but does not write."""
    header = b"CLOUDINI_V02" + struct.pack(
        "<IIIBBH",
        info.width,
        info.height,
        info.point_step,
        info.encoding_opt,
        info.compression_opt,
        len(info.fields),
    )
    for field in info.fields:
        name = field.name.encode()
        resolution = -1.0 if field.resolution is None else field.resolution
        header += struct.pack("<H", len(name)) + name
        header += struct.pack("<IBf", field.offset, field.type, resolution)
    return header


@pytest.mark.parametrize("version", [3, 4, 5, 6])
def test_header_roundtrip(version: int):
    info = EncodingInfo(
        fields=[
            PointField("x", 0, FieldType.FLOAT32, 0.001),
            PointField("intensity (raw): a", 4, FieldType.FLOAT32),
            PointField("-ring", 8, FieldType.UINT16),
            PointField("é", 10, FieldType.INT8),
            PointField("timestamp", 16, FieldType.FLOAT64, 1e-06),
        ],
        width=10,
        height=20,
        point_step=32,
        encoding_opt=EncodingOptions.LOSSY,
        compression_opt=CompressionOption.LZ4,
        version=version,
        encoding_config="mode",
    )
    encoder = PointcloudEncoder(info)

    encoded = encoder.encode(bytes(200 * 32))
    decoded, decoded_info = PointcloudDecoder().decode(encoded)

    assert encoded.startswith(encoder.header)
    assert encoder.header.startswith(b"CLOUDINI_V0%d\n" % version)
    assert decoded == bytes(200 * 32)
    assert decoded_info == info


def test_decode_v2_header():
    info = EncodingInfo(
        fields=[PointField("ring", 0, FieldType.UINT8), PointField("y", 4, FieldType.FLOAT32, 0.5)],
        width=12,
        height=1,
        point_step=8,
        encoding_opt=EncodingOptions.LOSSY,
        compression_opt=CompressionOption.NONE,
        version=2,
    )

    # Each point is its ring and a varint, where 1 is the code of a difference of 0.
    decoded, decoded_info = PointcloudDecoder().decode(create_v2_header(info) + b"\x07\x01" * 12)

    assert decoded == struct.pack("<B3xf", 7, 0.0) * 12
    assert decoded_info == info


def test_decode_without_header_raises():
    with pytest.raises(RuntimeError, match="Invalid magic header"):
        PointcloudDecoder().decode(b"not a point cloud")


@pytest.mark.parametrize("point_count", [0, 1, 11])
def test_decode_v2_with_missing_points_raises(point_count: int):
    info = EncodingInfo(
        fields=[PointField("ring", 0, FieldType.UINT8), PointField("flags", 1, FieldType.UINT8)],
        width=12,
        height=1,
        point_step=2,
        compression_opt=CompressionOption.NONE,
        version=2,
    )
    points = bytes(range(24))

    decoded, _ = PointcloudDecoder().decode(create_v2_header(info) + points)
    assert decoded == points
    with pytest.raises(RuntimeError, match="fewer points"):
        PointcloudDecoder().decode(create_v2_header(info) + points[: point_count * 2])


def test_decode_field_outside_the_point_raises():
    info = EncodingInfo(
        [PointField("x", 60, FieldType.FLOAT64)], width=64, point_step=64, version=2
    )

    with pytest.raises(RuntimeError, match="'x' is outside the point"):
        PointcloudDecoder().decode(create_v2_header(info) + bytes(8192))


def test_decode_invalid_header_raises():
    unknown_type = EncodingInfo([PointField("x", 0, FieldType.UNKNOWN)], width=1, point_step=4)
    too_large = EncodingInfo([], width=2**32 - 1, height=2**32 - 1, point_step=2**32 - 1)

    for info in (unknown_type, too_large):
        with pytest.raises(RuntimeError):
            PointcloudDecoder().decode(create_v2_header(info))
    with pytest.raises(RuntimeError, match="Invalid CloudINI header"):
        PointcloudDecoder().decode(create_v2_header(too_large))
    header = create_v2_header(EncodingInfo([PointField("x")], point_step=4))
    with pytest.raises(RuntimeError, match="Invalid CloudINI header"):
        PointcloudDecoder().decode(header.replace(b"x", b"\xff"))
