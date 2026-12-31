from __future__ import annotations

import hashlib
import http.client
import io
import os
import time
from types import SimpleNamespace
from typing import TYPE_CHECKING

import numpy as np
import pytest
from PIL import Image
from pymcap_cli.image_search import model
from pymcap_cli.image_search.model import (
    ImageModel,
    ModelFile,
    fetch_model_file,
    load_check_vector,
)
from pymcap_cli.image_search.space import SIGLIP2_B32

if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import NDArray


def _model_file(directory: Path, name: str, *, sha256: str | None = None) -> ModelFile:
    source = directory / name
    source.write_bytes(name.encode())
    return ModelFile(
        name, source.as_uri(), sha256 or hashlib.sha256(source.read_bytes()).hexdigest()
    )


class _FakeSession:
    """Stands in for onnxruntime: records the input, and answers with the check vector."""

    is_correct = True

    def __init__(
        self, path: str, _options: object = None, *, providers: list[str] | None = None
    ) -> None:
        self.path = path
        self.providers = providers or []
        self.pixels: NDArray[np.float32] | None = None

    def get_providers(self) -> list[str]:
        return self.providers

    def run(
        self, _names: list[str], inputs: dict[str, NDArray[np.float32]]
    ) -> list[NDArray[np.float32]]:
        self.pixels = inputs["pixel_values"]
        vector = (
            load_check_vector(SIGLIP2_B32)
            if self.is_correct
            else np.ones(SIGLIP2_B32.dimensions, np.float32)
        )
        return [np.tile(vector * 3, (len(self.pixels), 1))]


class _BrokenGpuSession(_FakeSession):
    def run(
        self, _names: list[str], inputs: dict[str, NDArray[np.float32]]
    ) -> list[NDArray[np.float32]]:
        self.is_correct = "CUDAExecutionProvider" not in self.providers
        return super().run(_names, inputs)


@pytest.fixture
def fake_runtime(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = tmp_path / "source"
    source.mkdir()
    monkeypatch.setattr(model, "IMAGE_MODEL", _model_file(source, "fp32.onnx"))
    monkeypatch.setattr(model, "IMAGE_MODEL_CPU", _model_file(source, "int8.onnx"))
    monkeypatch.setattr(model.ort, "InferenceSession", _FakeSession)
    monkeypatch.setattr(model.ort, "get_available_providers", lambda: ["CPUExecutionProvider"])
    monkeypatch.setattr(model, "_find_plugin_gpu", lambda _package: None)


def test_fetch_model_file_downloads_once(tmp_path: Path) -> None:
    file = _model_file(tmp_path, "model.onnx")

    path = fetch_model_file(file, tmp_path / "models")
    (tmp_path / "model.onnx").unlink()

    assert path.read_bytes() == b"model.onnx"
    assert fetch_model_file(file, tmp_path / "models") == path


def test_fetch_model_file_removes_old_unfinished_downloads(tmp_path: Path) -> None:
    models = tmp_path / "models"
    models.mkdir()
    old, young = models / "old.part", models / "young.part"
    old.touch()
    young.touch()
    two_days_ago = time.time() - 2 * 86_400
    os.utime(old, (two_days_ago, two_days_ago))

    fetch_model_file(_model_file(tmp_path, "model.onnx"), models)

    assert not old.exists()
    assert young.exists()


def test_fetch_model_file_replaces_a_damaged_one(tmp_path: Path) -> None:
    file = _model_file(tmp_path, "model.onnx")
    path = fetch_model_file(file, tmp_path / "models")
    path.write_bytes(b"damaged")

    assert fetch_model_file(file, tmp_path / "models").read_bytes() == b"model.onnx"


def test_fetch_model_file_rejects_changed_content(tmp_path: Path) -> None:
    file = _model_file(tmp_path, "model.onnx", sha256="0" * 64)

    with pytest.raises(OSError, match="damaged or was changed"):
        fetch_model_file(file, tmp_path / "models")

    assert list((tmp_path / "models").iterdir()) == []


def test_fetch_model_file_reports_a_broken_download_as_os_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _BrokenResponse(io.BytesIO):
        def read(self, _size: int | None = -1) -> bytes:
            raise http.client.IncompleteRead(b"")

    file = _model_file(tmp_path, "model.onnx")
    monkeypatch.setattr(model.urllib.request, "urlopen", lambda *_, **__: _BrokenResponse())

    with pytest.raises(OSError, match="broke off"):
        fetch_model_file(file, tmp_path / "models")


@pytest.mark.usefixtures("fake_runtime")
def test_image_model_embed_gives_whole_picture_and_quarters(tmp_path: Path) -> None:
    pixels = np.zeros((40, 60, 3), np.uint8)
    pixels[:20, 30:] = 255  # top right
    image_model = ImageModel(model_dir=tmp_path)

    vectors = image_model.embed([Image.fromarray(pixels)])

    assert vectors.shape == (1, SIGLIP2_B32.crops, SIGLIP2_B32.dimensions)
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=-1), 1, rtol=1e-5)
    seen = image_model._session.pixels
    assert seen.shape == (SIGLIP2_B32.crops, 3, 256, 256)
    assert [round(float(crop.mean()), 1) for crop in seen] == [-0.5, -1.0, 1.0, -1.0, -1.0]


@pytest.mark.usefixtures("fake_runtime")
def test_image_model_uses_fast_file_on_cpu(tmp_path: Path) -> None:
    image_model = ImageModel(model_dir=tmp_path)

    assert image_model.device_name == "CPU"
    assert image_model._session.path.endswith("int8.onnx")


@pytest.mark.usefixtures("fake_runtime")
def test_image_model_falls_back_when_fast_file_is_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    missing = ModelFile("int8.onnx", (tmp_path / "missing").as_uri(), "0" * 64)
    monkeypatch.setattr(model, "IMAGE_MODEL_CPU", missing)

    image_model = ImageModel(model_dir=tmp_path)

    assert image_model._session.path.endswith("fp32.onnx")
    assert "slower image model" in caplog.text


@pytest.mark.usefixtures("fake_runtime")
def test_image_model_uses_gpu_unless_forbidden(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        model.ort,
        "get_available_providers",
        lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"],
    )

    assert ImageModel(model_dir=tmp_path).device_name == "CUDA"
    assert ImageModel(device="gpu", model_dir=tmp_path).device_name == "CUDA"
    assert ImageModel(device="cpu", model_dir=tmp_path).device_name == "CPU"


@pytest.mark.usefixtures("fake_runtime")
def test_image_model_uses_core_ml_only_when_asked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(model.ort, "get_available_providers", lambda: ["CoreMLExecutionProvider"])

    assert ImageModel(model_dir=tmp_path).device_name == "CPU"
    assert ImageModel(device="gpu", model_dir=tmp_path).device_name == "Core ML"


@pytest.mark.usefixtures("fake_runtime")
def test_image_model_uses_the_gpu_of_a_plugin_after_one_that_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def find_gpu(package: str) -> str:
        if package == "onnxruntime_ep_openvino":
            raise RuntimeError("no driver")
        return "a GPU"

    options = SimpleNamespace(add_provider_for_devices=lambda *_args: None)
    monkeypatch.setattr(model, "_find_plugin_gpu", find_gpu)
    monkeypatch.setattr(model, "_create_session_options", lambda _threads: options)

    assert ImageModel(model_dir=tmp_path).device_name == "WebGPU"


@pytest.mark.usefixtures("fake_runtime")
def test_image_model_makes_openvino_compute_in_fp32(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    added: list[dict[str, str]] = []
    options = SimpleNamespace(add_provider_for_devices=lambda _gpus, config: added.append(config))
    monkeypatch.setattr(model, "_find_plugin_gpu", lambda _package: "a GPU")
    monkeypatch.setattr(model, "_create_session_options", lambda _threads: options)

    assert ImageModel(model_dir=tmp_path).device_name == "OpenVINO"
    assert added == [{"load_config": '{"GPU": {"INFERENCE_PRECISION_HINT": "f32"}}'}]


@pytest.mark.usefixtures("fake_runtime")
def test_image_model_uses_cpu_when_only_the_gpu_file_is_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    missing = ModelFile("fp32.onnx", (tmp_path / "missing").as_uri(), "0" * 64)
    monkeypatch.setattr(model, "IMAGE_MODEL", missing)
    monkeypatch.setattr(model.ort, "get_available_providers", lambda: ["CUDAExecutionProvider"])

    assert ImageModel(model_dir=tmp_path).device_name == "CPU"
    with pytest.raises(OSError, match="missing"):
        ImageModel(device="gpu", model_dir=tmp_path)


@pytest.mark.usefixtures("fake_runtime")
def test_image_model_does_not_trust_a_gpu_with_wrong_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(model.ort, "InferenceSession", _BrokenGpuSession)
    monkeypatch.setattr(model.ort, "get_available_providers", lambda: ["CUDAExecutionProvider"])

    assert ImageModel(model_dir=tmp_path).device_name == "CPU"
    assert "computes wrong results" in caplog.text
    with pytest.raises(ValueError, match="no usable GPU"):
        ImageModel(device="gpu", model_dir=tmp_path)


@pytest.mark.usefixtures("fake_runtime")
def test_image_model_requires_a_gpu_when_asked(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no usable GPU"):
        ImageModel(device="gpu", model_dir=tmp_path)


@pytest.mark.usefixtures("fake_runtime")
def test_image_model_refuses_invalid_numbers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    images = ImageModel(device="cpu", model_dir=tmp_path)
    monkeypatch.setattr(
        images._session, "run", lambda *_args: [np.full((5, 768), np.nan, np.float32)]
    )

    with pytest.raises(ArithmeticError, match="CPU"):
        images.embed([Image.new("RGB", (64, 48))])
