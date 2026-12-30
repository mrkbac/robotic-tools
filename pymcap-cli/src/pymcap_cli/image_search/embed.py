"""Turns the camera frames of a recording into the vectors to store."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

import numpy as np
from PIL import Image

from pymcap_cli.image_search.model import load_centers
from pymcap_cli.image_search.store import FrameVectors, RecordingVectors

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from numpy.typing import NDArray

    from pymcap_cli.image_search.space import VectorSpace

# Frames that differ in at most this many of 64 bits look the same. On driving data that skips 14%
# of the frames but only 2% of the objects; a standing robot saves far more.
_MAX_SAME_BITS = 3
_BATCH_SIZE = 6


@dataclass(frozen=True, slots=True)
class CameraFrame:
    topic: str
    log_time_ns: int
    image: Image.Image


class ImageEmbedder(Protocol):
    @property
    def space(self) -> VectorSpace: ...

    def embed(self, images: Sequence[Image.Image]) -> NDArray[np.float32]: ...


def difference_hash(image: Image.Image) -> int:
    """64 bits that change little while a picture looks the same."""
    small = image.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
    pixels = np.asarray(small, np.int16)
    return int.from_bytes(np.packbits(pixels[:, 1:] > pixels[:, :-1]).tobytes(), "big")


def vectors_to_bits(
    vectors: NDArray[np.float32], center: NDArray[np.float32]
) -> NDArray[np.uint64]:
    """One bit per number: whether it is above the average."""
    return np.packbits(vectors > center, axis=-1).view("<u8")


def vectors_to_int8(vectors: NDArray[np.float32]) -> NDArray[np.int8]:
    scale = 127 / np.abs(vectors).max(axis=-1, keepdims=True)
    return np.asarray(np.round(vectors * scale), np.int8)


def embed_frames(frames: Iterable[CameraFrame], model: ImageEmbedder) -> RecordingVectors:
    """Vectors of all ``frames`` except those that look like the last kept one of their topic."""
    space = model.space
    center = load_centers(space).image
    kept: list[FrameVectors] = []
    bits: list[NDArray[np.uint64]] = [np.empty((0, space.crops, space.bit_words), np.uint64)]
    batch: list[CameraFrame] = []
    last_hashes: dict[str, int] = {}

    def embed_batch() -> None:
        vectors = model.embed([frame.image for frame in batch])
        bits.append(vectors_to_bits(vectors, center))
        kept.extend(
            FrameVectors(frame.topic, frame.log_time_ns, vectors_to_int8(vectors[index]))
            for index, frame in enumerate(batch)
        )
        batch.clear()

    for frame in frames:
        frame_hash = difference_hash(frame.image)
        last_hash = last_hashes.get(frame.topic)
        if last_hash is not None and (frame_hash ^ last_hash).bit_count() <= _MAX_SAME_BITS:
            continue
        last_hashes[frame.topic] = frame_hash
        batch.append(frame)
        if len(batch) == _BATCH_SIZE:
            embed_batch()
    if batch:
        embed_batch()
    return RecordingVectors(kept, np.concatenate(bits))
