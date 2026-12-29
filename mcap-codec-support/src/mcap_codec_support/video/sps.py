"""Read the frame reordering depth from an H.264/H.265 sequence parameter set."""

from __future__ import annotations

_H264_HIGH_PROFILES = {44, 83, 86, 100, 110, 118, 122, 128, 134, 135, 138, 139, 244}
_CHROMA_444 = 3
_ASPECT_RATIO_EXTENDED = 255
# general_profile_space up to the last reserved bit, without general_level_idc.
_H265_PROFILE_BITS = 88
_H265_MAX_SUB_LAYERS = 8
_SLICE_TYPE_MAX_BYTES = 16
# Damaged data can look like an endless parameter set; real ones are far smaller.
_SPS_MAX_BYTES = 1024
_GOLOMB_MAX_ZEROS = 32


class _BitReader:
    def __init__(self, nal_unit: bytes) -> None:
        payload = nal_unit[:_SPS_MAX_BYTES].replace(b"\0\0\x03", b"\0\0")
        self._value = int.from_bytes(payload, "big")
        self._remaining = len(payload) * 8

    def bits(self, count: int) -> int:
        if count > self._remaining:
            raise ValueError("sequence parameter set is truncated")
        self._remaining -= count
        return (self._value >> self._remaining) & ((1 << count) - 1)

    def flag(self) -> bool:
        return self.bits(1) == 1

    def unsigned(self) -> int:
        """Read an unsigned Exp-Golomb code."""
        zeros = 0
        while not self.flag():
            zeros += 1
            if zeros > _GOLOMB_MAX_ZEROS:
                raise ValueError("Exp-Golomb code is too long")
        return (1 << zeros) - 1 + self.bits(zeros)

    def signed(self) -> int:
        """Read a signed Exp-Golomb code."""
        code = self.unsigned()
        return (code + 1) // 2 if code % 2 else -(code // 2)

    def skip_unsigned(self, count: int) -> None:
        for _ in range(count):
            self.unsigned()


def is_h264_b_slice(nal_unit: bytes) -> bool:
    """Whether a coded slice, given from its NAL header on, is predicted both ways."""
    try:
        reader = _BitReader(nal_unit[:_SLICE_TYPE_MAX_BYTES])
        reader.bits(8)  # NAL header
        reader.unsigned()  # first_mb_in_slice
        return reader.unsigned() % 5 == 1
    except ValueError:
        return False


def h264_sps_to_reorder_frames(sps: bytes) -> int | None:
    """Return ``max_num_reorder_frames``, or None if the stream does not state it."""
    reader = _BitReader(sps)
    reader.bits(8)  # NAL header
    profile = reader.bits(8)
    reader.bits(16)  # constraint flags, level
    reader.unsigned()  # seq_parameter_set_id
    if profile in _H264_HIGH_PROFILES:
        chroma_format = reader.unsigned()
        if chroma_format == _CHROMA_444:
            reader.flag()
        reader.skip_unsigned(2)  # bit depths
        reader.flag()
        if reader.flag():
            for index in range(12 if chroma_format == _CHROMA_444 else 8):
                if reader.flag():
                    _skip_h264_scaling_list(reader, 16 if index < 6 else 64)
    reader.unsigned()  # log2_max_frame_num
    poc_type = reader.unsigned()
    if poc_type == 0:
        reader.unsigned()
    elif poc_type == 1:
        reader.flag()
        reader.skip_unsigned(2)
        reader.skip_unsigned(reader.unsigned())
    reader.unsigned()  # max_num_ref_frames
    reader.flag()
    reader.skip_unsigned(2)  # size
    if not reader.flag():  # frame_mbs_only_flag
        reader.flag()
    reader.flag()
    if reader.flag():
        reader.skip_unsigned(4)  # cropping
    return _h264_vui_to_reorder_frames(reader) if reader.flag() else None


def _skip_h264_scaling_list(reader: _BitReader, size: int) -> None:
    last = 8
    for _ in range(size):
        last = (last + reader.signed()) % 256
        if last == 0:
            return


def _h264_vui_to_reorder_frames(reader: _BitReader) -> int | None:
    if reader.flag() and reader.bits(8) == _ASPECT_RATIO_EXTENDED:
        reader.bits(32)
    if reader.flag():  # overscan
        reader.flag()
    if reader.flag():  # video signal type
        reader.bits(4)
        if reader.flag():
            reader.bits(24)
    if reader.flag():  # chroma location
        reader.skip_unsigned(2)
    if reader.flag():  # timing
        reader.bits(65)
    has_hrd = False
    for _ in range(2):  # NAL, VCL
        if reader.flag():
            has_hrd = True
            _skip_h264_hrd(reader)
    if has_hrd:
        reader.flag()
    reader.flag()  # pic_struct_present_flag
    if not reader.flag():  # bitstream_restriction_flag
        return None
    reader.flag()
    reader.skip_unsigned(4)
    return reader.unsigned()


def _skip_h264_hrd(reader: _BitReader) -> None:
    count = reader.unsigned() + 1
    reader.bits(8)
    for _ in range(count):
        reader.skip_unsigned(2)
        reader.flag()
    reader.bits(20)


def h265_sps_to_reorder_frames(sps: bytes) -> int:
    """Return ``sps_max_num_reorder_pics`` of the highest temporal layer."""
    reader = _BitReader(sps)
    reader.bits(16)  # NAL header
    reader.bits(4)  # sps_video_parameter_set_id
    extra_layers = reader.bits(3)
    reader.flag()
    reader.bits(_H265_PROFILE_BITS + 8)
    layers = [(reader.flag(), reader.flag()) for _ in range(extra_layers)]
    if extra_layers:
        reader.bits(2 * (_H265_MAX_SUB_LAYERS - extra_layers))
    for has_profile, has_level in layers:
        reader.bits(_H265_PROFILE_BITS * has_profile + 8 * has_level)
    reader.unsigned()  # sps_seq_parameter_set_id
    if reader.unsigned() == _CHROMA_444:
        reader.flag()
    reader.skip_unsigned(2)  # size
    if reader.flag():
        reader.skip_unsigned(4)  # conformance window
    reader.skip_unsigned(3)  # bit depths, log2_max_pic_order_cnt_lsb
    reorder_frames = 0
    for _ in range(extra_layers + 1 if reader.flag() else 1):
        reader.unsigned()
        reorder_frames = reader.unsigned()
        reader.unsigned()
    return reorder_frames
