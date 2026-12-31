"""Search the catalog's recordings by what their cameras show. Needs the ``image-search`` extra."""

from __future__ import annotations

import sqlite3
import threading
import time
from functools import lru_cache
from typing import TYPE_CHECKING

from rich.markup import escape
from small_mcap import McapFile

from pymcap_cli.cmd.bridge._catalog_index import IndexPausedError, check_unchanged
from pymcap_cli.cmd.bridge._catalog_previews import camera_topics, time_bounds
from pymcap_cli.cmd.bridge._sensor_sampling import SensorSampler
from pymcap_cli.cmd.bridge._shared import console
from pymcap_cli.core.sensor_decoder import GeoFix, SensorKind, create_sensor_decoder, sensor_kind
from pymcap_cli.exporters.frame_image import decode_camera_image
from pymcap_cli.exporters.image_exporter import image_to_jpeg_thumbnail
from pymcap_cli.image_search.embed import CameraFrame, embed_frames
from pymcap_cli.image_search.model import (
    TEXT_MODEL,
    TOKENIZER,
    ImageModel,
    TextModel,
    default_model_dir,
    fetch_model_file,
)
from pymcap_cli.image_search.search import ImageIndex
from pymcap_cli.image_search.space import SIGLIP2_B32
from pymcap_cli.image_search.store import VectorStore

if TYPE_CHECKING:
    from collections.abc import Collection, Iterator, Sequence
    from pathlib import Path

    import numpy as np
    from numpy.typing import NDArray
    from PIL import Image

    from pymcap_cli.image_search.model import Device
    from pymcap_cli.image_search.search import ImageHit
    from pymcap_cli.image_search.space import VectorSpace
    from pymcap_cli.index.derived import JsonValue

# Things stay in view for 1.5 s at the median: this catches 70% of them, one second 90%.
_INTERVAL_NS = 2_000_000_000
# The names under which ROS's image_transport publishes compressed copies below a raw topic.
_TRANSPORTS = {"compressed", "ffmpeg", "foxglove"}
_HIT_WIDTH = 480
_STORE_NAME = "vectors.sqlite"


def open_vector_store(store: Path) -> VectorStore:
    path = store / _STORE_NAME
    try:
        return VectorStore(path, SIGLIP2_B32)
    except sqlite3.Error as exc:
        raise OSError(f"{path}: {exc}") from exc


class _WorkerModel:
    """The image model of a worker process. Raises IndexPausedError when it can't be used.

    onnxruntime's own errors have no common base class but Exception.
    """

    def __init__(self, device: Device, threads: int) -> None:
        self._threads = threads
        self._can_use_cpu = device == "auto"
        self._model = _load_model(device, threads)

    @property
    def space(self) -> VectorSpace:
        return self._model.space

    @property
    def device_name(self) -> str:
        return self._model.device_name

    def embed(self, images: Sequence[Image.Image]) -> NDArray[np.float32]:
        try:
            return self._model.embed(images)
        except Exception as exc:
            if not self._can_use_cpu or self.device_name == "CPU":
                raise IndexPausedError(f"{self.device_name}: {exc}") from exc
            # Such as when another program takes the GPU's memory.
            console.print(
                f"[yellow]Catalog image search goes on with the CPU,[/] {self.device_name} "
                f"failed: {escape(str(exc))}",
                soft_wrap=True,
            )
        self._model = _load_model("cpu", self._threads)
        return self.embed(images)


@lru_cache(maxsize=1)
def _load_image_model(device: Device, threads: int) -> _WorkerModel:
    """The model of this worker process."""
    return _WorkerModel(device, threads)


def _load_model(device: Device, threads: int) -> ImageModel:
    if not default_model_dir().is_dir():
        console.print("[dim]Catalog image search downloads its model, 450 to 700 MB, once.[/]")
    try:
        model = ImageModel(device=device, threads=threads)
        # Searching needs these. The first search shouldn't have to wait for the download.
        for file in (TEXT_MODEL, TOKENIZER):
            fetch_model_file(file, default_model_dir())
    except Exception as exc:
        raise IndexPausedError(str(exc)) from exc
    return model


def _searchable_topics(recording: McapFile) -> list[str]:
    """All cameras, but not the raw topics that are also there compressed."""
    summary = recording.summary
    assert summary is not None
    raw = {
        channel.topic
        for channel in summary.channels.values()
        if sensor_kind(summary.schemas.get(channel.schema_id)) is SensorKind.RAW_IMAGE
    }
    topics = camera_topics(recording)
    # Other topics below a raw one may be other cameras.
    copied = {
        base
        for base, _, name in (topic.rpartition("/") for topic in topics if topic not in raw)
        if name in _TRANSPORTS
    }
    return [topic for topic in topics if topic not in raw or topic not in copied]


def _read_frames(recording: McapFile) -> Iterator[CameraFrame]:
    bounds = None if recording.summary is None else time_bounds(recording, time.time_ns())
    if bounds is None:
        return
    topics = _searchable_topics(recording)
    sampler = SensorSampler(recording, topics, start_ns=bounds[0], end_ns=bounds[1])
    for sample in sampler.sample_every(_INTERVAL_NS):
        if isinstance(sample.message, GeoFix) or not bounds[0] <= sample.log_time_ns <= bounds[1]:
            continue
        try:
            image = decode_camera_image(sample.message)
        except Exception:  # noqa: BLE001, S112 - a damaged frame must not cost the others
            continue
        yield CameraFrame(sample.topic, sample.log_time_ns, image)


def embed_recording(
    path: Path, fingerprint: str, version: int, store: Path, device: Device, threads: int
) -> dict[str, JsonValue]:
    """Store the vectors of one MCAP's camera frames."""
    model = _load_image_model(device, threads)
    with McapFile.open(path) as recording:
        vectors = embed_frames(_read_frames(recording), model)
    check_unchanged(path, fingerprint)
    try:
        open_vector_store(store).put(fingerprint, vectors, version)
    except (OSError, sqlite3.Error) as exc:  # such as a full disk
        raise IndexPausedError(f"{store / _STORE_NAME}: {exc}") from exc
    return {"frames": len(vectors.frames), "device": model.device_name}


def read_frame_jpeg(path: Path, topic: str, log_time_ns: int) -> bytes | None:
    """The picture that a camera took at exactly this time, if there is one."""
    with McapFile.open(path) as recording:
        messages = recording.read_message(
            lambda channel, _schema: channel.topic == topic,
            start_time_ns=log_time_ns,
            end_time_ns=log_time_ns + 1,
        )
        for schema, channel, message in messages:
            decoder = create_sensor_decoder(channel.message_encoding, schema)
            decoded = None if decoder is None else decoder(message.data)
            if decoded is not None and not isinstance(decoded, GeoFix):
                return image_to_jpeg_thumbnail(decode_camera_image(decoded), _HIT_WIDTH)
    return None


class ImageSearcher:
    """Answers searches. Loads its model, about 300 MB, with the first one."""

    def __init__(self, store: Path) -> None:
        self._store = open_vector_store(store)
        self._lock = threading.Lock()
        self._model: TextModel | None = None
        self._index: ImageIndex | None = None

    def search(self, text: str, limit: int, fingerprints: Collection[str]) -> list[ImageHit]:
        """The best moments in these recordings. Raises OSError if the model can't be used."""
        if not fingerprints:
            return []  # without waiting for the model's download
        with self._lock:
            if self._index is None:
                self._index = ImageIndex(self._store)
            try:
                if self._model is None:
                    self._model = TextModel()
                vector = self._model.embed(text)
            except Exception as exc:  # onnxruntime's own errors have no other base class
                raise OSError(f"the model can't be used: {exc}") from exc
        self._index.refresh()
        return self._index.search_text(vector, limit, fingerprints=fingerprints)

    def searchable(self) -> set[str]:
        """The fingerprints of the recordings that are indexed."""
        return set(self._store.versions())
