"""Shared structural Protocols for encoder, decoder, and ROS message inputs."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from mcap_codec_support.video.common import DecompressedFrame, EncoderConfig


class RawImageMessage(Protocol):
    """Structural shape of a ROS ``sensor_msgs/Image`` message."""

    width: int
    height: int
    encoding: str
    step: int
    data: bytes


class CompressedImageMsg(Protocol):
    """Structural shape of a ROS ``sensor_msgs/CompressedImage`` message."""

    @property
    def data(self) -> bytes | bytearray | memoryview: ...


class _ChannelTopic(Protocol):
    @property
    def topic(self) -> str: ...


class DecodableImageMessage(Protocol):
    """Structural input to a backend's ``decode_image``.

    Only the decoded ROS message and the channel topic it arrived on are read,
    so both ``small_mcap.DecodedMessage`` and the live ``bridge proxy`` wrapper
    qualify without either depending on the other. ``decoded_message`` mirrors
    ``small_mcap``'s own ``Any`` — it is an arbitrary decoded ROS object.
    """

    @property
    def decoded_message(self) -> Any: ...

    @property
    def channel(self) -> _ChannelTopic: ...


class VideoEncoderProtocol(Protocol):
    """Encoder interface."""

    config: EncoderConfig

    def encode(self, frame: bytes) -> bytes | None: ...

    def flush_packets(self) -> list[bytes]: ...

    def close(self) -> None:
        """Release the encoder's native context / subprocess."""
        ...


class VideoDecompressorProtocol(Protocol):
    """Decompresses H.264/H.265 video packets to image data."""

    def decompress(self, video_data: bytes, codec: str) -> DecompressedFrame | None:
        """Decompress a single video packet."""
        ...

    def flush(self) -> list[DecompressedFrame]:
        """Flush any buffered frames from the decoder."""
        ...

    def close(self) -> None:
        """Stop the decoder and drop its buffered frames."""
        ...


class VideoCompressionBackend(Protocol):
    """Backend used by roscompress for CompressedVideo output."""

    label: str
    prefetch_supported: bool

    def test_encoder(self, encoder_name: str) -> bool: ...

    def resolve_encoder(self, codec: str) -> str: ...

    def decode_compressed(self, data: bytes) -> tuple[bytes, int, int]: ...

    def decode_image(
        self, msg: DecodableImageMessage, schema_name: str
    ) -> tuple[bytes, int, int]: ...

    def create_encoder(
        self,
        width: int,
        height: int,
        codec_name: str,
        quality: int,
        *,
        input_pix_fmt: str | None = None,
        scale: tuple[int, int] | None = None,
        extra_args: tuple[str, ...] = (),
        is_low_latency: bool = False,
    ) -> VideoEncoderProtocol: ...

    def get_pix_fmt(self, topic: str) -> str | None: ...
