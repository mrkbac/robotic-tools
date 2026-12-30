"""Tests for finding video keyframes."""

from pymcap_cli.core.video_keyframe import is_video_keyframe


def test_h264_keyframe_detection() -> None:
    assert is_video_keyframe(b"\x00\x00\x00\x01\x65\x88", "h264")
    assert not is_video_keyframe(b"\x00\x00\x01\x41\x9a", "h264")


def test_h265_keyframe_detection() -> None:
    assert is_video_keyframe(b"\x00\x00\x01\x26\x01", "h265")
    assert not is_video_keyframe(b"\x00\x00\x01\x02\x01", "h265")


def test_vp9_keyframe_detection() -> None:
    # VP9 uncompressed header, MSB-first: frame_marker=0b10, profile 0,
    # show_existing_frame=0, then frame_type (0=key). 0x80 = key, 0x84 = inter.
    assert is_video_keyframe(b"\x80", "vp9")
    assert not is_video_keyframe(b"\x84", "vp9")


def test_av1_keyframe_detection() -> None:
    # A sequence-header OBU (type 1) precedes every AV1 key frame; a lone
    # frame OBU (type 6) marks an inter frame. Header byte layout:
    # forbidden(1) type(4) extension(1) has_size(1) reserved(1).
    seq_header_obu = b"\x0a\x01\x00"  # type=1, has_size=1, size=1
    frame_obu = b"\x32\x01\x00"  # type=6, has_size=1, size=1
    assert is_video_keyframe(seq_header_obu, "av1")
    assert not is_video_keyframe(frame_obu, "av1")


def test_h26x_keyframe_detection_looks_past_parameter_sets() -> None:
    sps_pps = b"\x00\x00\x00\x01\x67\x42\x00\x00\x00\x01\x68\xce"
    assert is_video_keyframe(sps_pps + b"\x00\x00\x01\x65\x88", "h264")
    assert not is_video_keyframe(sps_pps, "h264")
    assert not is_video_keyframe(b"\x00\x00\x01", "h264")
