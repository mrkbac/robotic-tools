"""SigLIP 2 (ViT-B/32, 256 px): turns pictures and texts into vectors that can be compared."""

from __future__ import annotations

import hashlib
import http.client
import importlib
import importlib.resources
import importlib.util
import json
import logging
import os
import tempfile
import time
import urllib.request
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np
import onnxruntime as ort
from PIL import Image
from platformdirs import user_cache_dir
from tokenizers import Tokenizer

from pymcap_cli.image_search.space import SIGLIP2_B32, VectorSpace

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

Device = Literal["auto", "cpu", "gpu"]

_IMAGE_SIZE = 256
_MAX_TOKENS = 64
_DOWNLOAD_CHUNK = 1 << 20
_DOWNLOAD_TIMEOUT = 60
_STALE_DOWNLOAD_S = 86_400
# Separate packages that add a GPU to onnxruntime, the fastest first. OpenVINO is for Intel's.
_GPU_PLUGINS = {"onnxruntime_ep_openvino": "OpenVINO", "onnxruntime_ep_webgpu": "WebGPU"}
# By default OpenVINO computes in fp16 on GPUs, whatever the model has. See IMAGE_MODEL.
_GPU_PLUGIN_OPTIONS = {
    "OpenVINO": {"load_config": json.dumps({"GPU": {"INFERENCE_PRECISION_HINT": "f32"}})}
}
_MIN_CHECK_SIMILARITY = 0.98

# Per space: the average image vector, the average text vector, and the check picture's vector.
_REFERENCE_VECTORS = {SIGLIP2_B32: "reference_vectors.bin"}

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ModelFile:
    name: str
    url: str
    sha256: str


_HUGGING_FACE = (
    "https://huggingface.co/onnx-community/siglip2-base-patch32-256-ONNX/resolve/"
    "7efccb86b5b6601bfe9e14326e1c11b40b68d44c"
)
# Not the smaller fp16 file: some numbers get too large for fp16, and GPUs compute wrong vectors.
IMAGE_MODEL = ModelFile(
    "image-fp32.onnx",
    f"{_HUGGING_FACE}/onnx/vision_model.onnx",
    "0ddb7507cfcb54c2cd503029949add9dc6586de67164bb69c2c09588cdcc9719",
)
# Three times faster on CPUs. Not the int8 file on Hugging Face, whose vectors are far off: here the
# second MLP layers of blocks 0, 5 and 9 stay float, so the vectors match those of IMAGE_MODEL.
IMAGE_MODEL_CPU = ModelFile(
    "image-int8.onnx",
    "https://github.com/mrkbac/robotic-tools/releases/download/image-search-model-1/"
    "siglip2-b32-256-vision-int8.onnx",
    "4d818a3351dcff1745c2ee6ee52be4ad09bced9c9d0d0d4120fb75c02868d610",
)
TEXT_MODEL = ModelFile(
    "text-int8.onnx",
    f"{_HUGGING_FACE}/onnx/text_model_int8.onnx",
    "a65f51ba64196b88b58566de1ac8dcc09437701c02094606da70fad27723fbb7",
)
TOKENIZER = ModelFile(
    "tokenizer.json",
    f"{_HUGGING_FACE}/tokenizer.json",
    "cb9140fae3ac5122c972d37adf83e1248471a38147ad76f8215c8872c6fd8322",
)


def default_model_dir() -> Path:
    return Path(user_cache_dir("pymcap-cli")) / "image-search-models"


def _has_content(path: Path, sha256: str) -> bool:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as stream:
            while chunk := stream.read(_DOWNLOAD_CHUNK):
                digest.update(chunk)
    except FileNotFoundError:
        return False
    return digest.hexdigest() == sha256


def fetch_model_file(file: ModelFile, directory: Path) -> Path:
    """The local path of ``file``, downloaded first if it is missing or damaged.

    Raises OSError if the download fails or its content is not the expected one.
    """
    path = directory / f"{file.sha256[:12]}-{file.name}"
    if _has_content(path, file.sha256):
        return path
    directory.mkdir(parents=True, exist_ok=True)
    # What killed processes left. Another process may be writing the younger ones.
    for stale_path in directory.glob("*.part"):
        with suppress(FileNotFoundError):
            if time.time() - stale_path.stat().st_mtime > _STALE_DOWNLOAD_S:
                stale_path.unlink()
    digest = hashlib.sha256()
    descriptor, tmp_name = tempfile.mkstemp(dir=directory, suffix=".part")
    tmp_path = Path(tmp_name)
    try:
        with (
            os.fdopen(descriptor, "wb") as output,
            urllib.request.urlopen(file.url, timeout=_DOWNLOAD_TIMEOUT) as response,  # noqa: S310
        ):
            while chunk := response.read(_DOWNLOAD_CHUNK):
                digest.update(chunk)
                output.write(chunk)
        if digest.hexdigest() != file.sha256:
            raise OSError(f"downloaded {file.name} is damaged or was changed: {file.url}")
        tmp_path.replace(path)
    except http.client.HTTPException as exc:
        raise OSError(f"download of {file.name} broke off: {exc!r}") from exc
    finally:
        tmp_path.unlink(missing_ok=True)
    return path


def normalize(vectors: NDArray[np.float32]) -> NDArray[np.float32]:
    return vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)


def _read_reference_vectors(space: VectorSpace) -> NDArray[np.float32]:
    """Average image vector, average text vector, and the vector of the check picture.

    The averages come from 10,000 crops of COCO and BDD100K pictures and from 1,105 texts.
    """
    resource = importlib.resources.files("pymcap_cli.image_search") / _REFERENCE_VECTORS[space]
    return (
        np.frombuffer(resource.read_bytes(), "<f2").reshape(3, space.dimensions).astype(np.float32)
    )


@dataclass(frozen=True, slots=True)
class Centers:
    """The average image and text vector: the zero points when a number is cut down to one bit."""

    image: NDArray[np.float32]
    text: NDArray[np.float32]


def load_centers(space: VectorSpace) -> Centers:
    image, text, _ = _read_reference_vectors(space)
    return Centers(image, text)


def load_check_vector(space: VectorSpace) -> NDArray[np.float32]:
    return normalize(_read_reference_vectors(space)[2])


def _create_session_options(threads: int) -> ort.SessionOptions:
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.log_severity_level = 3
    return options


def _find_plugin_gpu(package: str) -> ort.OrtEpDevice | None:
    """The GPU of a separate package, if that is installed and finds one."""
    if importlib.util.find_spec(package) is None:
        return None
    plugin = importlib.import_module(package)
    name = plugin.get_ep_name()
    # Registering a library twice is an error.
    if not any(device.ep_name == name for device in ort.get_ep_devices()):
        ort.register_execution_provider_library(name, plugin.get_library_path())
    return next(
        (
            device
            for device in ort.get_ep_devices()
            if device.ep_name == name and device.device.type == ort.OrtHardwareDeviceType.GPU
        ),
        None,
    )


def _create_check_picture() -> Image.Image:
    rows, columns = np.mgrid[0:_IMAGE_SIZE, 0:_IMAGE_SIZE]
    pixels = np.stack([rows, columns, (rows // 32 + columns // 32) % 2 * 255], axis=-1)
    return Image.fromarray(pixels.astype(np.uint8))


class ImageModel:
    """Turns pictures into vectors, on the GPU if there is a working one and ``device`` allows it.

    Raises OSError if the model can't be downloaded, and ValueError if ``device`` is "gpu" but no
    GPU can be used.
    """

    space = SIGLIP2_B32

    def __init__(
        self, *, device: Device = "auto", threads: int = 0, model_dir: Path | None = None
    ) -> None:
        self._model_dir = model_dir if model_dir is not None else default_model_dir()
        self._threads = threads
        self._is_gpu_required = device == "gpu"
        if device != "cpu" and self._use_gpu():
            return
        if device == "gpu":
            raise ValueError("no usable GPU found")
        self.device_name = "CPU"
        self._session = ort.InferenceSession(
            str(self._fetch_cpu_model()),
            _create_session_options(threads),
            providers=["CPUExecutionProvider"],
        )

    def embed(self, images: Sequence[Image.Image]) -> NDArray[np.float32]:
        """Unit vectors, shaped (images, crops, dimensions).

        Raises ArithmeticError if the device computes invalid numbers.
        """
        crops = []
        for image in images:
            rgb = image.convert("RGB")
            width, height = rgb.size
            x, y = width // 2, height // 2
            for box in (
                (0, 0, width, height),
                (0, 0, x, y),
                (x, 0, width, y),
                (0, y, x, height),
                (x, y, width, height),
            ):
                crop = rgb.resize((_IMAGE_SIZE, _IMAGE_SIZE), Image.Resampling.BICUBIC, box=box)
                crops.append(np.asarray(crop, np.float32))
        pixels = (np.stack(crops) / 127.5 - 1).transpose(0, 3, 1, 2)
        output = self._session.run(["pooler_output"], {"pixel_values": pixels})[0]
        vectors = np.asarray(output, np.float32)
        if not np.isfinite(vectors).all():
            raise ArithmeticError(f"the {self.device_name} computed invalid numbers")
        return normalize(vectors).reshape(len(images), self.space.crops, self.space.dimensions)

    def _use_gpu(self) -> bool:
        available = ort.get_available_providers()
        cuda = "CUDAExecutionProvider"
        if cuda in available and self._try_gpu("CUDA", provider=cuda):
            return True
        for package, name in _GPU_PLUGINS.items():
            try:
                gpu = _find_plugin_gpu(package)
            # onnxruntime's own errors have no common base class but Exception.
            except Exception as exc:  # noqa: BLE001
                logger.warning("%s can't be used: %s", name, exc)
                continue
            if gpu is not None and self._try_gpu(name, plugin_gpu=gpu):
                return True
        # On an M4 Max it is slower than the CPU and needs more of it, so only when asked for.
        core_ml = "CoreMLExecutionProvider"
        return (
            self._is_gpu_required
            and core_ml in available
            and self._try_gpu("Core ML", provider=core_ml)
        )

    def _try_gpu(
        self, name: str, *, provider: str | None = None, plugin_gpu: ort.OrtEpDevice | None = None
    ) -> bool:
        """Start on this GPU, and keep it only if it computes a known vector right."""
        try:
            path = str(fetch_model_file(IMAGE_MODEL, self._model_dir))
        except OSError as exc:
            if self._is_gpu_required:
                raise
            logger.warning("%s is not used, its model can't be loaded: %s", name, exc)
            return False
        options = _create_session_options(self._threads)
        try:
            if plugin_gpu is not None:
                options.add_provider_for_devices([plugin_gpu], _GPU_PLUGIN_OPTIONS.get(name, {}))
            providers = [provider, "CPUExecutionProvider"] if provider is not None else None
            self._session = ort.InferenceSession(path, options, providers=providers)
            # onnxruntime quietly takes the CPU if it can't load a provider's libraries.
            if provider is not None and provider not in self._session.get_providers():
                return False
            similarity = float(
                self.embed([_create_check_picture()])[0, 0] @ load_check_vector(self.space)
            )
        # onnxruntime's own errors have no common base class but Exception.
        except Exception as exc:  # noqa: BLE001
            logger.warning("%s can't be used: %s", name, exc)
            return False
        if not similarity > _MIN_CHECK_SIMILARITY:
            logger.warning("%s is not used, it computes wrong results", name)
            return False
        self.device_name = name
        return True

    def _fetch_cpu_model(self) -> Path:
        try:
            return fetch_model_file(IMAGE_MODEL_CPU, self._model_dir)
        except OSError as exc:
            logger.warning("Using the slower image model, the fast one can't be loaded: %s", exc)
            return fetch_model_file(IMAGE_MODEL, self._model_dir)


class TextModel:
    """Turns search texts, in many languages, into vectors comparable with those of pictures."""

    space = SIGLIP2_B32

    def __init__(self, *, threads: int = 0, model_dir: Path | None = None) -> None:
        directory = model_dir if model_dir is not None else default_model_dir()
        self._tokenizer = Tokenizer.from_file(str(fetch_model_file(TOKENIZER, directory)))
        self._session = ort.InferenceSession(
            str(fetch_model_file(TEXT_MODEL, directory)),
            _create_session_options(threads),
            providers=["CPUExecutionProvider"],
        )

    def embed(self, text: str) -> NDArray[np.float32]:
        """The unit vector of ``text``. The model was trained on lowercase texts."""
        tokens = self._tokenizer.encode(text.lower()).ids[:_MAX_TOKENS]
        padded = np.zeros((1, _MAX_TOKENS), np.int64)
        padded[0, : len(tokens)] = tokens
        output = self._session.run(["pooler_output"], {"input_ids": padded})[0]
        return normalize(np.asarray(output, np.float32))[0]
