# ruff: noqa: PLC0415
"""Tests for the decompressors and DecompressDecoderFactory."""

import io
from types import SimpleNamespace

import pytest
from mcap_ros2_support_fast import ROS2EncoderFactory
from small_mcap import McapWriter, read_message_decoded


def _ns(value):
    """Recursively wrap dicts/lists in SimpleNamespace to mimic CDR-decoded messages."""
    if isinstance(value, dict):
        return SimpleNamespace(**{k: _ns(v) for k, v in value.items()})
    if isinstance(value, list):
        return [_ns(item) for item in value]
    return value


FOXGLOVE_COMPRESSED_VIDEO = """\
builtin_interfaces/Time timestamp
string frame_id
uint8[] data
string format

================================================================================
MSG: builtin_interfaces/Time
int32 sec
uint32 nanosec"""

COMPRESSED_POINTCLOUD2 = """\
std_msgs/Header header
uint32 height
uint32 width
sensor_msgs/PointField[] fields
bool is_bigendian
uint32 point_step
uint32 row_step
uint8[] compressed_data
bool is_dense
string format

================================================================================
MSG: sensor_msgs/PointField
uint8 INT8    = 1
uint8 UINT8   = 2
uint8 INT16   = 3
uint8 UINT16  = 4
uint8 INT32   = 5
uint8 UINT32  = 6
uint8 FLOAT32 = 7
uint8 FLOAT64 = 8
string name
uint32 offset
uint8  datatype
uint32 count

================================================================================
MSG: std_msgs/Header
builtin_interfaces/Time stamp
string frame_id

================================================================================
MSG: builtin_interfaces/Time
int32 sec
uint32 nanosec"""


def _create_compressed_video_mcap(
    frames: list[tuple[int, bytes, str]],
    *,
    topic: str = "/camera/compressed_video",
) -> io.BytesIO:
    buf = io.BytesIO()
    writer = McapWriter(buf, encoder_factory=ROS2EncoderFactory())
    writer.start()

    writer.add_schema(
        1, "foxglove_msgs/msg/CompressedVideo", "ros2msg", FOXGLOVE_COMPRESSED_VIDEO.encode()
    )
    writer.add_channel(1, topic, "cdr", 1)

    for log_time, video_data, fmt in frames:
        msg = {
            "timestamp": {"sec": log_time // 1_000_000_000, "nanosec": log_time % 1_000_000_000},
            "frame_id": "camera_link",
            "data": video_data,
            "format": fmt,
        }
        writer.add_message_encode(channel_id=1, log_time=log_time, publish_time=log_time, data=msg)

    writer.finish()
    buf.seek(0)
    return buf


def _create_compressed_pointcloud_mcap(
    clouds: list[tuple[int, dict]],
    *,
    topic: str = "/lidar/compressed",
) -> io.BytesIO:
    buf = io.BytesIO()
    writer = McapWriter(buf, encoder_factory=ROS2EncoderFactory())
    writer.start()

    writer.add_schema(
        1,
        "point_cloud_interfaces/msg/CompressedPointCloud2",
        "ros2msg",
        COMPRESSED_POINTCLOUD2.encode(),
    )
    writer.add_channel(1, topic, "cdr", 1)

    for log_time, cloud_msg in clouds:
        writer.add_message_encode(
            channel_id=1, log_time=log_time, publish_time=log_time, data=cloud_msg
        )

    writer.finish()
    buf.seek(0)
    return buf


def _create_foxglove_compressed_pointcloud_mcap(
    clouds: list[tuple[int, dict]],
    *,
    topic: str = "/lidar/compressed",
) -> io.BytesIO:
    from mcap_codec_support.pointcloud import (
        FOXGLOVE_COMPRESSED_POINTCLOUD,
        FOXGLOVE_COMPRESSED_POINTCLOUD_SCHEMA,
    )

    buf = io.BytesIO()
    writer = McapWriter(buf, encoder_factory=ROS2EncoderFactory())
    writer.start()

    writer.add_schema(
        1,
        FOXGLOVE_COMPRESSED_POINTCLOUD_SCHEMA,
        "ros2msg",
        FOXGLOVE_COMPRESSED_POINTCLOUD.encode(),
    )
    writer.add_channel(1, topic, "cdr", 1)

    for log_time, cloud_msg in clouds:
        writer.add_message_encode(
            channel_id=1, log_time=log_time, publish_time=log_time, data=cloud_msg
        )

    writer.finish()
    buf.seek(0)
    return buf


def _encode_solid_frames(
    encoder_name: str, colors: list[tuple[int, int, int]], *, width: int = 64, height: int = 32
) -> list[bytes]:
    from mcap_codec_support.video.ffmpeg import FFmpegVideoEncoder

    encoder = FFmpegVideoEncoder(width, height, encoder_name, input_pix_fmt="rgb24")
    packets = [encoder.encode(bytes(color) * (width * height)) for color in colors]
    packets.extend(encoder.flush_packets())
    return [packet for packet in packets if packet is not None]


def _make_h264_keyframe() -> bytes:
    (packet,) = _encode_solid_frames("libx264", [(0, 0, 0)])
    return packet


def _make_compressed_pointcloud(n_points: int = 10) -> tuple[bytes, bytes]:
    import numpy as np
    from pureini import (
        CompressionOption,
        EncodingInfo,
        EncodingOptions,
        FieldType,
        PointcloudEncoder,
        PointField,
    )

    point_step = 12
    raw_data = np.random.default_rng(42).random((n_points, 3), dtype=np.float32)
    raw_bytes = raw_data.tobytes()

    info = EncodingInfo(
        fields=[
            PointField(name="x", offset=0, type=FieldType.FLOAT32),
            PointField(name="y", offset=4, type=FieldType.FLOAT32),
            PointField(name="z", offset=8, type=FieldType.FLOAT32),
        ],
        width=n_points,
        height=1,
        point_step=point_step,
        encoding_opt=EncodingOptions.NONE,
        compression_opt=CompressionOption.ZSTD,
    )

    encoder = PointcloudEncoder(info)
    compressed = encoder.encode(raw_bytes)
    return compressed, raw_bytes


def _make_pointcloud2():
    import numpy as np
    from pointcloud2 import create_cloud, fields_from_dtype

    points = np.array(
        [
            (1.0, 2.0, 3.0, 10.0, 1),
            (4.0, 5.0, 6.0, 20.0, 2),
            (7.0, 8.0, 9.0, 30.0, 3),
        ],
        dtype=[
            ("x", np.float32),
            ("y", np.float32),
            ("z", np.float32),
            ("intensity", np.float32),
            ("ring", np.uint16),
        ],
    )
    header = SimpleNamespace(
        stamp=SimpleNamespace(sec=12, nanosec=345),
        frame_id="lidar",
    )
    return create_cloud(header, fields_from_dtype(points.dtype), points)


# ---------------------------------------------------------------------------
# Video decompressor tests
# ---------------------------------------------------------------------------


class TestVideoDecompressor:
    def test_decompress_h264_to_jpeg(self):
        from mcap_codec_support.video.ffmpeg import FFmpegVideoDecompressor

        dec = FFmpegVideoDecompressor("compressed", 80)
        h264_data = _make_h264_keyframe()

        result = dec.decompress(h264_data, "h264")
        assert result is not None
        assert result.is_jpeg is True
        assert result.data[:2] == b"\xff\xd8"

    def test_decompress_h264_to_raw(self):
        from mcap_codec_support.video.ffmpeg import FFmpegVideoDecompressor

        dec = FFmpegVideoDecompressor("raw", 90)
        h264_data = _make_h264_keyframe()

        result = dec.decompress(h264_data, "h264")
        assert result is not None
        assert result.is_jpeg is False
        assert result.height == 32
        assert result.width == 64
        assert len(result.data) == 64 * 32 * 3


class TestVideoDecompressFactoryTimestamp:
    """Test that VideoDecompressFactory preserves timestamps in the output message."""

    def test_timestamp_preserved_in_compressed_output(self):
        from mcap_codec_support.video import EncoderMode, VideoDecompressFactory

        h264_data = _make_h264_keyframe()
        log_time = 999 * 1_000_000_000 + 12345

        buf = _create_compressed_video_mcap([(log_time, h264_data, "h264")])
        factory = VideoDecompressFactory(
            video_format="compressed", jpeg_quality=90, backend=EncoderMode.FFMPEG_CLI
        )

        for msg in read_message_decoded(buf, decoder_factories=[factory]):
            assert msg.decoded_message is not None
            header = msg.decoded_message.header
            assert header.stamp.sec == 999
            assert header.stamp.nanosec == 12345
            assert header.frame_id == "camera_link"
            assert msg.decoded_message.format == "jpeg"
            assert msg.decoded_message.data[:2] == b"\xff\xd8"
            break
        else:
            raise AssertionError("No messages decoded")

    def test_delayed_frames_keep_their_own_timestamp(self, monkeypatch):
        from mcap_codec_support.video import VideoDecompressFactory
        from mcap_codec_support.video.common import DecompressedFrame

        def frame(skipped_packets: int) -> DecompressedFrame:
            return DecompressedFrame(b"", 1, 1, is_jpeg=True, skipped_packets=skipped_packets)

        # The first frame comes one packet late, and the third packet is damaged.
        results = [None, frame(0), frame(0), None, frame(1)]
        factory = VideoDecompressFactory()
        monkeypatch.setattr(
            factory,
            "_get_decompressor",
            lambda _channel_id: SimpleNamespace(decompress=lambda _data, _codec: results.pop(0)),
        )
        packets = [(sec * 1_000_000_000, b"packet", "h264") for sec in range(5)]

        stamps = [
            message.decoded_message.header.stamp.sec if message.decoded_message else None
            for message in read_message_decoded(
                _create_compressed_video_mcap(packets), decoder_factories=[factory]
            )
        ]

        assert stamps == [None, 0, 1, None, 3]


# ---------------------------------------------------------------------------
# Pointcloud decompressor tests
# ---------------------------------------------------------------------------


class TestPointCloudDecompressor:
    def test_roundtrip_decompress(self):
        from mcap_codec_support.pointcloud import PointCloudDecompressFactory

        compressed, original = _make_compressed_pointcloud(n_points=100)
        factory = PointCloudDecompressFactory()

        msg = {
            "header": {"stamp": {"sec": 10, "nanosec": 0}, "frame_id": "lidar"},
            "height": 1,
            "width": 100,
            "fields": [
                {"name": "x", "offset": 0, "datatype": 7, "count": 1},
                {"name": "y", "offset": 4, "datatype": 7, "count": 1},
                {"name": "z", "offset": 8, "datatype": 7, "count": 1},
            ],
            "is_bigendian": False,
            "point_step": 12,
            "row_step": 1200,
            "compressed_data": compressed,
            "is_dense": True,
            "format": "cloudini",
        }

        result = factory._decompress(_ns(msg))
        assert result.header.stamp.sec == 10
        assert result.header.frame_id == "lidar"
        assert result.height == 1
        assert result.width == 100
        assert result.point_step == 12
        assert result.is_dense is True
        assert result.data == original
        assert not hasattr(result, "compressed_data")

    def test_preserves_metadata(self):
        from mcap_codec_support.pointcloud import PointCloudDecompressFactory

        compressed, _ = _make_compressed_pointcloud(n_points=5)
        factory = PointCloudDecompressFactory()

        fields = [
            {"name": "x", "offset": 0, "datatype": 7, "count": 1},
            {"name": "y", "offset": 4, "datatype": 7, "count": 1},
            {"name": "z", "offset": 8, "datatype": 7, "count": 1},
        ]

        msg = {
            "header": {"stamp": {"sec": 42, "nanosec": 123}, "frame_id": "velodyne"},
            "height": 1,
            "width": 5,
            "fields": fields,
            "is_bigendian": False,
            "point_step": 12,
            "row_step": 60,
            "compressed_data": compressed,
            "is_dense": False,
            "format": "cloudini",
        }

        result = factory._decompress(_ns(msg))
        assert result.header.frame_id == "velodyne"
        actual_fields = [
            (field.name, field.offset, field.datatype, field.count) for field in result.fields
        ]
        expected_fields = [
            (field["name"], field["offset"], field["datatype"], field["count"]) for field in fields
        ]
        assert actual_fields == expected_fields
        assert result.is_bigendian is False
        assert result.row_step == 60

    def test_cloudini_from_foxglove_schema_uses_payload_layout(self):
        from mcap_codec_support.pointcloud import PointCloudDecompressFactory

        compressed, original = _make_compressed_pointcloud(n_points=7)
        factory = PointCloudDecompressFactory()

        msg = {
            "timestamp": {"sec": 42, "nanosec": 123},
            "frame_id": "velodyne",
            "pose": {
                "position": {"x": 0.0, "y": 0.0, "z": 0.0},
                "orientation": {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0},
            },
            "data": compressed,
            "format": "cloudini",
        }

        result = factory._decompress(_ns(msg))
        assert result.header.frame_id == "velodyne"
        assert result.height == 1
        assert result.width == 7
        assert [field.name for field in result.fields] == ["x", "y", "z"]
        assert result.data == original


# ---------------------------------------------------------------------------
# Factory integration tests
# ---------------------------------------------------------------------------


class TestVideoDecompressFactory:
    def test_decode_compressed_video_from_mcap(self):
        from mcap_codec_support.video import VideoDecompressFactory

        h264_data = _make_h264_keyframe()
        buf = _create_compressed_video_mcap([(1_000_000_000, h264_data, "h264")])

        factory = VideoDecompressFactory()
        results = list(read_message_decoded(buf, decoder_factories=[factory]))

        assert len(results) == 1
        decoded = results[0].decoded_message
        assert decoded is not None
        assert decoded.format == "jpeg"
        assert decoded.data[:2] == b"\xff\xd8"

    def test_multi_topic_gets_separate_decoders(self):
        from mcap_codec_support.video import VideoDecompressFactory

        h264_data = _make_h264_keyframe()

        buf = io.BytesIO()
        writer = McapWriter(buf, encoder_factory=ROS2EncoderFactory())
        writer.start()

        writer.add_schema(
            1, "foxglove_msgs/msg/CompressedVideo", "ros2msg", FOXGLOVE_COMPRESSED_VIDEO.encode()
        )
        writer.add_channel(1, "/cam_left", "cdr", 1)
        writer.add_channel(2, "/cam_right", "cdr", 1)

        msg = {
            "timestamp": {"sec": 1, "nanosec": 0},
            "frame_id": "cam",
            "data": h264_data,
            "format": "h264",
        }
        writer.add_message_encode(channel_id=1, log_time=1, publish_time=1, data=msg)
        writer.add_message_encode(channel_id=2, log_time=2, publish_time=2, data=msg)

        writer.finish()
        buf.seek(0)

        factory = VideoDecompressFactory()
        results = list(read_message_decoded(buf, decoder_factories=[factory]))

        assert len(results) == 2
        for r in results:
            decoded = r.decoded_message
            assert decoded is not None
            assert decoded.format == "jpeg"

        # Factory should have created 2 separate decompressors
        assert len(factory._decompressors) == 2

    def test_multi_frame_jpeg_output(self):
        from mcap_codec_support.video import VideoDecompressFactory

        h264_data = _make_h264_keyframe()
        buf = _create_compressed_video_mcap(
            [
                (1_000_000_000, h264_data, "h264"),
                (2_000_000_000, h264_data, "h264"),
            ]
        )
        messages = read_message_decoded(
            buf,
            decoder_factories=[VideoDecompressFactory(video_format="compressed")],
        )

        decoded = [message.decoded_message for message in messages]

        assert len(decoded) == 2
        assert all(frame is not None and frame.data[:2] == b"\xff\xd8" for frame in decoded)

    @pytest.mark.parametrize("codec", ["h264", "h265", "vp9", "av1"])
    def test_video_codec_matrix_raw_output(self, codec):
        from mcap_codec_support.video import VideoDecompressFactory, get_software_encoder
        from mcap_codec_support.video.ffmpeg import check_encoder_cli

        encoder_name = get_software_encoder(codec)
        if not check_encoder_cli(encoder_name):
            pytest.skip(f"ffmpeg has no {encoder_name}")

        colors = [(200, 40, 40), (40, 200, 40), (40, 40, 200)]
        packets = _encode_solid_frames(encoder_name, colors, width=64, height=64)
        assert len(packets) == 3

        buf = _create_compressed_video_mcap(
            [((index + 1) * 1_000_000_000, packet, codec) for index, packet in enumerate(packets)]
        )
        messages = read_message_decoded(
            buf,
            decoder_factories=[VideoDecompressFactory(video_format="raw")],
        )

        decoded = [message.decoded_message for message in messages]

        assert len(decoded) == 3
        for frame, color in zip(decoded, colors, strict=True):
            assert frame is not None
            assert len(frame.data) == 64 * 64 * 3
            center = (32 * 64 + 32) * 3
            assert tuple(frame.data[center : center + 3]) == pytest.approx(color, abs=12)


class TestVideoDecompressFactoryFlush:
    def test_flush_all_empty(self):
        from mcap_codec_support.video import VideoDecompressFactory

        factory = VideoDecompressFactory()
        frames = factory.flush_all()
        assert frames == []

    def test_flush_all_after_decoding(self):
        from mcap_codec_support.video import VideoDecompressFactory

        # Feed 1 keyframe through the factory and verify flush works
        h264_data = _make_h264_keyframe()
        buf = _create_compressed_video_mcap([(1_000_000_000, h264_data, "h264")])

        factory = VideoDecompressFactory()
        decoded = [
            msg
            for msg in read_message_decoded(buf, decoder_factories=[factory])
            if msg.decoded_message is not None
        ]
        flushed = factory.flush_all()

        # The single keyframe should decode immediately (no buffering)
        assert len(decoded) == 1
        assert decoded[0].decoded_message.format == "jpeg"
        assert flushed == []
        # Verify decompressor was created for the channel
        assert len(factory._decompressors) == 1


class TestPointCloudDecompressFactory:
    def test_decode_compressed_pointcloud_from_mcap(self):
        from mcap_codec_support.pointcloud import PointCloudDecompressFactory

        compressed, original = _make_compressed_pointcloud(n_points=50)

        cloud_msg = {
            "header": {"stamp": {"sec": 1, "nanosec": 0}, "frame_id": "lidar"},
            "height": 1,
            "width": 50,
            "fields": [
                {"name": "x", "offset": 0, "datatype": 7, "count": 1},
                {"name": "y", "offset": 4, "datatype": 7, "count": 1},
                {"name": "z", "offset": 8, "datatype": 7, "count": 1},
            ],
            "is_bigendian": False,
            "point_step": 12,
            "row_step": 600,
            "compressed_data": compressed,
            "is_dense": True,
            "format": "cloudini",
        }

        buf = _create_compressed_pointcloud_mcap([(1_000_000_000, cloud_msg)])

        factory = PointCloudDecompressFactory()
        results = list(read_message_decoded(buf, decoder_factories=[factory]))

        assert len(results) == 1
        decoded = results[0].decoded_message
        assert decoded.data == original
        assert decoded.width == 50

    def test_decode_cloudini_foxglove_from_mcap(self):
        from mcap_codec_support.pointcloud import PointCloudDecompressFactory

        compressed, original = _make_compressed_pointcloud(n_points=4)
        cloud_msg = {
            "timestamp": {"sec": 1, "nanosec": 0},
            "frame_id": "lidar",
            "pose": {
                "position": {"x": 0.0, "y": 0.0, "z": 0.0},
                "orientation": {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0},
            },
            "data": compressed,
            "format": "cloudini",
        }

        buf = _create_foxglove_compressed_pointcloud_mcap([(1_000_000_000, cloud_msg)])

        factory = PointCloudDecompressFactory()
        results = list(read_message_decoded(buf, decoder_factories=[factory]))

        assert len(results) == 1
        decoded = results[0].decoded_message
        assert decoded.data == original
        assert decoded.width == 4

    def test_decode_draco_compressed_pointcloud2_from_mcap(self):
        pytest.importorskip("DracoPy")
        import numpy as np
        from mcap_codec_support.pointcloud import (
            DracoPointCloudCompressor,
            PointCloudDecompressFactory,
            build_compressed_pointcloud2_message,
        )
        from pointcloud2 import read_points

        pointcloud = _make_pointcloud2()
        compressor = DracoPointCloudCompressor(resolution=0.001, compression_level=4)
        cloud_msg = build_compressed_pointcloud2_message(
            pointcloud,
            compressor.compress(pointcloud),
            fmt="draco",
        )
        buf = _create_compressed_pointcloud_mcap([(1_000_000_000, cloud_msg)])

        factory = PointCloudDecompressFactory()
        results = list(read_message_decoded(buf, decoder_factories=[factory]))

        assert len(results) == 1
        decoded = results[0].decoded_message
        assert decoded.header.frame_id == "lidar"
        points = read_points(decoded)
        np.testing.assert_allclose(points["x"], [1.0, 4.0, 7.0], atol=0.01)
        np.testing.assert_allclose(points["intensity"], [10.0, 20.0, 30.0], atol=0.01)
        np.testing.assert_array_equal(points["ring"], [1, 2, 3])


class TestBothFactoriesTogether:
    def test_create_decoder_factories_includes_specialized_and_fallback(self):
        from mcap_codec_support import create_decoder_factories
        from mcap_codec_support.pointcloud import PointCloudDecompressFactory
        from mcap_codec_support.video import VideoDecompressFactory
        from mcap_ros2_support_fast.decoder import DecoderFactory

        factories = create_decoder_factories()

        assert [type(factory) for factory in factories] == [
            VideoDecompressFactory,
            PointCloudDecompressFactory,
            DecoderFactory,
        ]

    def test_non_compressed_topics_pass_through(self):
        """With both factories, non-matching schemas should raise (no CDR fallback)."""
        from mcap_codec_support.pointcloud import PointCloudDecompressFactory
        from mcap_codec_support.video import VideoDecompressFactory
        from mcap_ros2_support_fast.decoder import DecoderFactory

        buf = io.BytesIO()
        writer = McapWriter(buf, encoder_factory=ROS2EncoderFactory())
        writer.start()

        schema_text = "int32 data"
        writer.add_schema(1, "std_msgs/msg/Int32", "ros2msg", schema_text.encode())
        writer.add_channel(1, "/counter", "cdr", 1)

        writer.add_message_encode(channel_id=1, log_time=1, publish_time=1, data={"data": 42})
        writer.finish()
        buf.seek(0)

        # The decompress factories don't handle Int32 — need a CDR factory too
        factories = [VideoDecompressFactory(), PointCloudDecompressFactory(), DecoderFactory()]
        results = list(read_message_decoded(buf, decoder_factories=factories))

        assert len(results) == 1
        assert results[0].decoded_message.data == 42
