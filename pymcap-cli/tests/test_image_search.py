from __future__ import annotations

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from typing import TYPE_CHECKING

import numpy as np
import pytest
from PIL import Image
from pymcap_cli.image_search import embed, model, search
from pymcap_cli.image_search.embed import CameraFrame, difference_hash, embed_frames
from pymcap_cli.image_search.model import load_centers, normalize
from pymcap_cli.image_search.search import ImageIndex
from pymcap_cli.image_search.space import SIGLIP2_B32, VectorSpace
from pymcap_cli.image_search.store import VectorStore

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from numpy.typing import NDArray

SECOND = 1_000_000_000
CROPS, DIMENSIONS = SIGLIP2_B32.crops, SIGLIP2_B32.dimensions


class _FakeModel:
    """Gives every picture the vectors that were made up for it."""

    space = SIGLIP2_B32

    def __init__(self) -> None:
        self.vectors: dict[int, NDArray[np.float32]] = {}
        self.batch_sizes: list[int] = []

    def embed(self, images: Sequence[Image.Image]) -> NDArray[np.float32]:
        self.batch_sizes.append(len(images))
        return np.stack([self.vectors[id(image)] for image in images])


def _picture(seed: int) -> Image.Image:
    pixels = np.random.default_rng(seed).integers(0, 256, (8, 9, 3), np.uint8)
    return Image.fromarray(pixels).resize((90, 80), Image.Resampling.NEAREST)


def _vectors(seed: int, shape: tuple[int, ...]) -> NDArray[np.float32]:
    noise = np.random.default_rng(seed).normal(size=(*shape, DIMENSIONS))
    return normalize(noise.astype(np.float32))


def _put(
    store: VectorStore,
    fingerprint: str,
    vectors: Sequence[NDArray[np.float32]],
    *,
    step_ns: int = 60 * SECOND,
    topic: str = "/CAM_FRONT",
    space: VectorSpace = SIGLIP2_B32,
    version: int = 1,
) -> None:
    model = _FakeModel()
    model.space = space
    frames = []
    for index, vector in enumerate(vectors):
        image = _picture(index)
        model.vectors[id(image)] = vector
        frames.append(CameraFrame(topic, index * step_ns, image))
    store.put(fingerprint, embed_frames(frames, model), version)


@pytest.fixture
def store(tmp_path: Path) -> VectorStore:
    return VectorStore(tmp_path / "vectors.sqlite", SIGLIP2_B32)


def test_difference_hash_reads_brightness_steps() -> None:
    rising = Image.fromarray(np.tile(np.arange(0, 90, 10, np.uint8), (8, 1)))
    falling = Image.fromarray(np.tile(np.arange(80, -10, -10).astype(np.uint8), (8, 1)))

    assert difference_hash(rising) == 2**64 - 1
    assert difference_hash(falling) == 0


def test_embed_frames_skips_frames_like_the_last_of_their_topic() -> None:
    model = _FakeModel()
    first, second = _picture(1), _picture(2)
    for image in (first, second):
        model.vectors[id(image)] = _vectors(0, (CROPS,))
    frames = [
        CameraFrame("/CAM_FRONT", 0, first),
        CameraFrame("/CAM_BACK", 1, first),
        CameraFrame("/CAM_FRONT", 2, first),
        CameraFrame("/CAM_FRONT", 3, second),
        CameraFrame("/CAM_FRONT", 4, first),
    ]

    result = embed_frames(frames, model)

    assert [(frame.topic, frame.log_time_ns) for frame in result.frames] == [
        ("/CAM_FRONT", 0),
        ("/CAM_BACK", 1),
        ("/CAM_FRONT", 3),
        ("/CAM_FRONT", 4),
    ]


def test_embed_frames_keeps_order_over_batches(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(embed, "_BATCH_SIZE", 2)
    model = _FakeModel()
    images = [_picture(seed) for seed in range(5)]
    vectors = _vectors(3, (5, CROPS))
    model.vectors = {id(image): vector for image, vector in zip(images, vectors, strict=True)}

    result = embed_frames(
        [CameraFrame("/CAM_FRONT", index, image) for index, image in enumerate(images)], model
    )

    assert model.batch_sizes == [2, 2, 1]
    stored = np.stack([frame.vectors for frame in result.frames]).astype(np.float32)
    assert np.sum(normalize(stored) * vectors, axis=-1).min() > 0.999
    is_above = np.unpackbits(result.bits.view(np.uint8), axis=-1).astype(bool)
    np.testing.assert_array_equal(is_above, vectors > load_centers(SIGLIP2_B32).image)


def test_vector_store_remembers_recordings_without_frames(store: VectorStore) -> None:
    _put(store, "empty", [])

    assert store.versions().keys() == {"empty"}
    assert ImageIndex(store).search_image(_vectors(0, ()), 5) == []


def test_image_index_search_image_finds_whole_picture_and_quarter(store: VectorStore) -> None:
    first, second = _vectors(1, (4, CROPS)), _vectors(2, (3, CROPS))
    _put(store, "scene-0061", first)
    _put(store, "without-camera", [])
    _put(store, "scene-0103", second, topic="/CAM_BACK")
    index = ImageIndex(store)

    whole = index.search_image(first[2, 0], 1)[0]
    quarter = index.search_image(second[1, 3], 1)[0]

    assert (whole.fingerprint, whole.topic, whole.log_time_ns) == (
        "scene-0061",
        "/CAM_FRONT",
        120 * SECOND,
    )
    assert (quarter.fingerprint, quarter.topic, quarter.log_time_ns) == (
        "scene-0103",
        "/CAM_BACK",
        60 * SECOND,
    )


def test_image_index_search_scores_half_whole_half_best_quarter(store: VectorStore) -> None:
    query = np.zeros(DIMENSIONS, np.float32)
    query[0] = 1
    vectors = np.zeros((1, CROPS, DIMENSIONS), np.float32)
    # Unit vectors whose similarity to the query is their first number.
    for crop, similarity in enumerate((0.6, 0.0, 0.8, 0.28, -1.0)):
        vectors[0, crop, 0] = similarity
        vectors[0, crop, 1] = np.sqrt(1 - similarity**2)
    _put(store, "scene-0061", vectors)

    for hits in (
        ImageIndex(store).search_text(query, 5),
        ImageIndex(store).search_image(query, 5),
    ):
        assert [hit.score for hit in hits] == [pytest.approx(0.7, abs=0.01)]


def test_image_index_search_gives_one_hit_per_scene(store: VectorStore) -> None:
    same = np.repeat(_vectors(1, (1, CROPS)), 7, axis=0)
    _put(store, "scene-0061", same, step_ns=4 * SECOND)
    _put(store, "scene-0103", same[:1])

    hits = ImageIndex(store).search_image(same[0, 0], 10)

    assert sorted((hit.fingerprint, hit.log_time_ns) for hit in hits) == [
        ("scene-0061", 0),
        ("scene-0061", 12 * SECOND),
        ("scene-0061", 24 * SECOND),
        ("scene-0103", 0),
    ]


def test_image_index_search_only_in_wanted_recordings(
    store: VectorStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(search, "_CANDIDATES", 2)
    vectors = _vectors(1, (6, CROPS))
    _put(store, "scene-0061", vectors)
    _put(store, "scene-0103", _vectors(2, (3, CROPS)))
    index = ImageIndex(store)

    best = index.search_image(vectors[4, 0], 5)
    limited = index.search_image(vectors[4, 0], 5, fingerprints={"scene-0103"})

    assert (best[0].fingerprint, best[0].log_time_ns) == ("scene-0061", 240 * SECOND)
    assert len(best) == 2
    assert {hit.fingerprint for hit in limited} == {"scene-0103"}
    assert index.search_image(vectors[4, 0], 5, fingerprints=set()) == []


def test_image_index_search_is_not_crowded_out_by_one_scene(
    store: VectorStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(search, "_CANDIDATES", 4)
    monkeypatch.setattr(search, "_CANDIDATES_PER_SCENE", 2)
    query = _vectors(1, (1, CROPS))
    close = normalize(query + _vectors(2, (1, CROPS)) * 0.5)
    _put(store, "scene-0061", np.repeat(query, 40, axis=0), step_ns=SECOND // 10)
    _put(store, "scene-0103", close)

    hits = ImageIndex(store).search_image(query[0, 0], 20)

    assert [hit.fingerprint for hit in hits] == ["scene-0061", "scene-0103"]


def test_vector_store_can_be_created_by_many_threads_at_once(tmp_path: Path) -> None:
    for attempt in range(10):
        path = tmp_path / str(attempt) / "vectors.sqlite"
        with ThreadPoolExecutor(8) as pool:
            stores = list(pool.map(lambda _, path=path: VectorStore(path, SIGLIP2_B32), range(8)))
        assert stores[0].versions().keys() == set()


def test_image_index_refresh_takes_over_new_replaced_and_deleted(store: VectorStore) -> None:
    old, new = _vectors(1, (1, CROPS)), _vectors(2, (1, CROPS))
    index = ImageIndex(store)
    _put(store, "scene-0061", old)
    assert index.search_image(old[0, 0], 5) == []

    index.refresh()
    assert index.search_image(old[0, 0], 5)[0].score > 0.4

    _put(store, "scene-0061", new)
    assert index.search_image(new[0, 0], 5) == []
    index.refresh()
    assert index.search_image(new[0, 0], 5)[0].score > 0.4

    store.delete("scene-0061")
    index.refresh()
    assert index.search_image(new[0, 0], 5) == []
    assert store.versions().keys() == set()


def test_image_index_finds_the_right_recordings_over_many_blocks(
    store: VectorStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(search, "_BLOCK_FRAMES", 4)
    wanted = {f"scene-{seed}": _vectors(seed, (seed % 4, CROPS)) for seed in range(1, 12)}
    index = ImageIndex(store)
    for fingerprint, vectors in wanted.items():
        _put(store, fingerprint, vectors)
        index.refresh()
    for fingerprint in ("scene-2", "scene-9"):
        store.delete(fingerprint)
        del wanted[fingerprint]
    index.refresh()

    for fresh_or_grown in (index, ImageIndex(store)):
        for fingerprint, vectors in wanted.items():
            for position, vector in enumerate(vectors):
                best = fresh_or_grown.search_image(vector[0], 1)[0]
                assert (best.fingerprint, best.log_time_ns) == (fingerprint, position * 60 * SECOND)


def test_vector_store_keeps_spaces_of_any_shape_apart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Another model may have longer vectors, and only one per picture."""
    path = tmp_path / "vectors.sqlite"
    other = VectorSpace("other model", dimensions=1152, crops=1)
    zeros = np.zeros((3, other.dimensions), "<f2")
    monkeypatch.setitem(model._REFERENCE_VECTORS, other, str(tmp_path / "reference.bin"))
    (tmp_path / "reference.bin").write_bytes(zeros.tobytes())
    noise = np.random.default_rng(1).normal(size=(4, 1, other.dimensions)).astype(np.float32)
    vectors = normalize(noise)
    first, second = VectorStore(path, SIGLIP2_B32), VectorStore(path, other)
    _put(first, "scene-0061", _vectors(1, (1, CROPS)))
    _put(second, "scene-0061", vectors, space=other)
    _put(second, "scene-0103", vectors, space=other)
    second.delete("scene-0103")

    assert (first.versions().keys(), second.versions().keys()) == ({"scene-0061"}, {"scene-0061"})
    best = ImageIndex(second).search_image(vectors[2, 0], 1)[0]
    assert (best.log_time_ns, round(best.score, 2)) == (2 * 60 * SECOND, 1.0)
    second.delete("scene-0061")
    assert len(ImageIndex(first).search_image(_vectors(0, ()), 5)) == 1


def test_image_index_refresh_notices_a_file_that_was_made_again(tmp_path: Path) -> None:
    path = tmp_path / "vectors.sqlite"
    old, new = _vectors(1, (1, CROPS)), _vectors(2, (1, CROPS))
    store = VectorStore(path, SIGLIP2_B32)
    _put(store, "scene-0061", old)
    index = ImageIndex(store)
    for file in tmp_path.iterdir():
        file.unlink()
    _put(VectorStore(path, SIGLIP2_B32), "scene-0103", new)

    index.refresh()

    assert [hit.fingerprint for hit in index.search_image(new[0, 0], 5)] == ["scene-0103"]


def test_vector_store_put_keeps_the_vectors_of_a_newer_version(store: VectorStore) -> None:
    newer, older = _vectors(1, (2, CROPS)), _vectors(2, (1, CROPS))
    _put(store, "scene-0061", newer, version=2)

    _put(store, "scene-0061", older, version=1)

    assert store.versions() == {"scene-0061": 2}
    assert len(ImageIndex(store).search_image(newer[0, 0], 10)) == 2

    _put(store, "scene-0061", older, version=3)

    assert store.versions() == {"scene-0061": 3}
    assert len(ImageIndex(store).search_image(newer[0, 0], 10)) == 1


def test_vector_store_leaves_the_file_of_a_newer_version_alone(tmp_path: Path) -> None:
    path = tmp_path / "vectors.sqlite"
    VectorStore(path, SIGLIP2_B32)
    with closing(sqlite3.connect(path)) as db:
        db.execute("PRAGMA user_version = 2")

    with pytest.raises(sqlite3.DatabaseError, match="newer"):
        VectorStore(path, SIGLIP2_B32)
