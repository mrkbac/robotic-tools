"""Turn camera messages of any kind into full-size pictures."""

from __future__ import annotations

import importlib.util
import shutil
from typing import TYPE_CHECKING

from pymcap_cli.core.sensor_decoder import CompressedImage, RawImage
from pymcap_cli.exporters.image_exporter import decode_compressed_image, raw_image_to_pil

if TYPE_CHECKING:
    from PIL.Image import Image as PILImage

    from pymcap_cli.core.sensor_decoder import CameraImage, VideoPacket


def has_video_support() -> bool:
    """Whether video can be decoded, without downloading a portable ffmpeg to find out."""
    return importlib.util.find_spec("mcap_codec_support") is not None and (
        shutil.which("ffmpeg") is not None
        or importlib.util.find_spec("portable_ffmpeg") is not None
    )


def decode_camera_image(image: CameraImage) -> PILImage:
    """The full-size picture in a camera message; for video that has to be a keyframe.

    Raises ValueError or OSError if it is damaged or in an unsupported format.
    """
    if isinstance(image, RawImage):
        return raw_image_to_pil(image)
    if isinstance(image, CompressedImage):
        return decode_compressed_image(image.data)
    return _decode_keyframe(image)


def _decode_keyframe(packet: VideoPacket) -> PILImage:
    from mcap_codec_support.video.common import VideoEncoderError  # noqa: PLC0415
    from mcap_codec_support.video.compression import create_video_decompressor  # noqa: PLC0415

    # A decoder may hold a frame back until the next packet, so each keyframe gets its own.
    decompressor = create_video_decompressor()
    try:
        frame = decompressor.decompress(packet.data, packet.format)
        frames = decompressor.flush() if frame is None else [frame]
    except VideoEncoderError as exc:
        raise ValueError(f"video keyframe does not decode: {exc}") from exc
    finally:
        decompressor.close()
    if not frames:
        raise ValueError("video keyframe gave no picture")
    return decode_compressed_image(frames[0].data)
