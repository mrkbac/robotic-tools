"""Contracts of the Python API and of the checks around Cloudini."""

import struct
import subprocess
import sys

import pureini
import pytest

PUBLIC_API = {
    "CompressionOption",
    "EncodingInfo",
    "EncodingOptions",
    "FieldType",
    "PointField",
    "PointcloudDecoder",
    "PointcloudEncoder",
}


def test_public_api_is_minimal():
    assert set(pureini.__all__) == PUBLIC_API
    assert PUBLIC_API.issubset(vars(pureini))


def test_default_wire_format_is_current_cloudini_version():
    info = pureini.EncodingInfo(
        fields=[
            pureini.PointField(
                name="x",
                offset=0,
                type=pureini.FieldType.FLOAT32,
                resolution=0.001,
            )
        ],
        width=1,
        height=1,
        point_step=4,
        compression_opt=pureini.CompressionOption.NONE,
    )

    encoded = pureini.PointcloudEncoder(info).encode(b"\0\0\0\0")

    assert isinstance(encoded, bytes)
    assert info.version == 5
    assert encoded.startswith(b"CLOUDINI_V05\n")


def test_v5_adaptive_integer_roundtrip():
    info = pureini.EncodingInfo(
        fields=[
            pureini.PointField(
                name="x",
                offset=0,
                type=pureini.FieldType.FLOAT32,
                resolution=0.001,
            ),
            pureini.PointField(
                name="ring",
                offset=4,
                type=pureini.FieldType.UINT16,
            ),
        ],
        width=8,
        height=1,
        point_step=6,
        compression_opt=pureini.CompressionOption.NONE,
    )
    cloud = b"".join(
        struct.pack("<fH", value, ring)
        for value, ring in zip(range(8), [3, 3, 3, 4, 4, 4, 4, 4], strict=True)
    )

    encoded = pureini.PointcloudEncoder(info).encode(cloud)
    decoded, decoded_info = pureini.PointcloudDecoder().decode(encoded)

    decoded_points = list(struct.iter_unpack("<fH", decoded))
    assert [value for value, _ in decoded_points] == pytest.approx(range(8), abs=0.00051)
    assert [ring for _, ring in decoded_points] == [3, 3, 3, 4, 4, 4, 4, 4]
    assert decoded_info == info


def test_decoder_handles_empty_cloud_with_large_point_step():
    info = pureini.EncodingInfo(
        fields=[],
        width=0,
        height=1,
        point_step=2**32 - 1,
        compression_opt=pureini.CompressionOption.NONE,
    )

    decoded, decoded_info = pureini.PointcloudDecoder().decode(
        pureini.PointcloudEncoder(info).header
    )

    assert decoded == b""
    assert decoded_info.point_step == 2**32 - 1


@pytest.mark.parametrize(
    "stage",
    [
        b"\x02"
        + struct.pack("<I", 2)
        + struct.pack("<H", 7)
        + b"\x01"
        + struct.pack("<H", 8)
        + b"\xff" * 9
        + b"\x01",
        b"\x03" + struct.pack("<I", 2) + b"\x01\x01" + b"\x03" + b"\xff" * 9 + b"\x01",
    ],
)
def test_decoder_rejects_overflowing_adaptive_run_length(stage: bytes):
    info = pureini.EncodingInfo(
        fields=[
            pureini.PointField(
                name="ring",
                offset=0,
                type=pureini.FieldType.UINT16,
            )
        ],
        width=2,
        height=1,
        point_step=2,
        encoding_opt=pureini.EncodingOptions.LOSSY,
        compression_opt=pureini.CompressionOption.NONE,
        version=5,
    )
    encoded = pureini.PointcloudEncoder(info).header + struct.pack("<I", len(stage)) + stage

    with pytest.raises(RuntimeError, match="run exceeds point count"):
        pureini.PointcloudDecoder().decode(encoded)


def test_decoder_rejects_overflowing_unsigned_varint():
    info = pureini.EncodingInfo(
        fields=[
            pureini.PointField(
                name="ring",
                offset=0,
                type=pureini.FieldType.UINT16,
            )
        ],
        width=1,
        height=1,
        point_step=2,
        encoding_opt=pureini.EncodingOptions.LOSSY,
        compression_opt=pureini.CompressionOption.NONE,
        version=5,
    )
    stage = b"\x02" + struct.pack("<I", 1) + struct.pack("<H", 7) + b"\x80" * 9 + b"\x02"
    encoded = pureini.PointcloudEncoder(info).header + struct.pack("<I", len(stage)) + stage

    with pytest.raises(RuntimeError, match="does not fill chunk"):
        pureini.PointcloudDecoder().decode(encoded)


@pytest.mark.parametrize(
    ("stage", "message"),
    [
        (bytes(8) + b"\x01" + bytes(8), "reused before it is set"),
        (bytes(8) + b"\xff\x1f" + bytes(8), "window larger than the value"),
    ],
)
def test_decoder_rejects_invalid_gorilla_window(stage: bytes, message: str):
    info = pureini.EncodingInfo(
        fields=[
            pureini.PointField(
                name="timestamp",
                offset=0,
                type=pureini.FieldType.FLOAT64,
            )
        ],
        width=2,
        height=1,
        point_step=8,
        encoding_opt=pureini.EncodingOptions.LOSSLESS,
        compression_opt=pureini.CompressionOption.NONE,
        version=4,
    )
    encoded = pureini.PointcloudEncoder(info).header + struct.pack("<I", len(stage)) + stage

    with pytest.raises(RuntimeError, match=message):
        pureini.PointcloudDecoder().decode(encoded)


def test_encoder_without_point_step_raises():
    with pytest.raises(RuntimeError, match="point_step cannot be 0"):
        pureini.PointcloudEncoder(pureini.EncodingInfo()).encode(b"")


def test_encoder_with_field_outside_the_point_raises():
    info = pureini.EncodingInfo([pureini.PointField("x", 2)], width=1, point_step=4)

    with pytest.raises(RuntimeError, match="does not fit in point_step"):
        pureini.PointcloudEncoder(info).encode(bytes(4))


@pytest.mark.parametrize(
    ("name", "message"),
    [("", "not a string"), ("a#b", "header cannot hold"), (" a", "header cannot hold")],
)
def test_encoder_rejects_names_that_the_header_cannot_hold(name: str, message: str):
    info = pureini.EncodingInfo([pureini.PointField(name)], width=1, point_step=4)
    encoder = pureini.PointcloudEncoder(info)

    with pytest.raises(RuntimeError, match=message):
        encoder.encode(bytes(4))
    assert encoder.preprocess(bytes(4)) == (bytes(4), None, False)


@pytest.mark.parametrize("encoding_config", ["a#b", "a\n  - name: b"])
def test_encoder_rejects_config_that_the_header_cannot_hold(encoding_config: str):
    info = pureini.EncodingInfo(point_step=4, encoding_config=encoding_config)

    with pytest.raises(RuntimeError):
        pureini.PointcloudEncoder(info).encode(b"")


def test_encoder_in_a_daemon_thread_survives_exit():
    script = """
import threading, time, pureini
info = pureini.EncodingInfo([pureini.PointField("x", 0, resolution=0.001)], 400000, 1, 4)
encoder = pureini.PointcloudEncoder(info)
encoder.encode(bytes(1600000))
def work():
    while True:
        encoder.encode(bytes(1600000))
threading.Thread(target=work, daemon=True).start()
time.sleep(0.1)
"""
    result = subprocess.run([sys.executable, "-c", script], check=False, capture_output=True)
    assert (result.returncode, result.stderr) == (0, b"")


def test_encoding_info_takes_any_iterable_of_fields():
    point_field = pureini.PointField("x")

    assert pureini.EncodingInfo(iter([point_field])).fields == [point_field]
    assert pureini.EncodingInfo(None).fields == []


def test_encoder_info_is_a_copy():
    encoder = pureini.PointcloudEncoder(
        pureini.EncodingInfo([pureini.PointField("x")], width=1, point_step=4)
    )
    encoder.info.point_step = 8

    assert encoder.info.point_step == 4
    with pytest.raises(RuntimeError, match="has 8 bytes"):
        encoder.encode(bytes(8))


@pytest.mark.parametrize("version", [5, 6])
def test_decoder_rejects_trailing_chunk_data(version: int):
    info = pureini.EncodingInfo(
        [pureini.PointField("ring", 0, pureini.FieldType.UINT16)],
        width=1,
        point_step=2,
        compression_opt=pureini.CompressionOption.NONE,
        version=version,
    )
    encoded = bytearray(pureini.PointcloudEncoder(info).encode(bytes(2)))
    header_size = encoded.index(0) + 1
    chunk_size = struct.unpack_from("<I", encoded, header_size)[0]
    struct.pack_into("<I", encoded, header_size, chunk_size + 1)
    encoded.append(0)

    with pytest.raises(RuntimeError, match="trailing bytes"):
        pureini.PointcloudDecoder().decode(encoded)
