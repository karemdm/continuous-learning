"""The NumPy side of OWLv2: padding, boxes, regions, exemplar and text queries, and the fake network."""

import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from continuous_learning.ml.core.runner import RUN_SCRIPT

sys.path.insert(0, str(Path(RUN_SCRIPT).parent))
try:
    import _owl
finally:
    sys.path.remove(str(Path(RUN_SCRIPT).parent))


def found_of(boxes: list[list[float]], objectness: list[float], vectors: list[list[float]]) -> dict:
    """The patches of an image as the network gives them."""
    return {
        "boxes": np.asarray(boxes, dtype=np.float32),
        "objectness": np.asarray(objectness, dtype=np.float32),
        "vectors": np.asarray(vectors, dtype=np.float32),
    }


def test_pad_square_keeps_the_image_at_the_top_left_and_pads_in_grey():
    image = Image.new("RGB", (40, 20), (255, 0, 0))
    square = np.asarray(_owl.pad_square(image))
    assert square.shape == (40, 40, 3)
    assert tuple(square[0, 0]) == (255, 0, 0) and tuple(square[39, 0]) == _owl.PAD_GREY


def test_relative_boxes_turn_square_centres_into_image_shares_clipped():
    centres = np.asarray([[0.25, 0.25, 0.5, 0.5], [0.5, 0.9, 0.2, 0.4]], dtype=np.float32)
    boxes = _owl.relative_boxes(centres, 50, 100)  # a 100 x 50 image padded to a 100 square
    np.testing.assert_allclose(boxes[0], [0.0, 0.0, 0.5, 1.0], atol=1e-6)
    np.testing.assert_allclose(boxes[1], [0.4, 1.0, 0.2, 0.0], atol=1e-6)  # below the image: no height


def test_top_regions_keep_the_most_likely_objects_first():
    found = found_of(
        [[0, 0, 0.1, 0.1], [0.2, 0, 0.1, 0.1], [0.4, 0, 0.1, 0.1]], [0.1, 0.9, 0.5], [[1, 0]] * 3
    )
    regions = _owl.top_regions(found, 2)
    np.testing.assert_allclose(regions["boxes"][:, 0], [0.2, 0.4])
    assert regions["vectors"].shape == (2, 2) and regions["vectors"].dtype == np.float32


def test_query_embedding_takes_the_most_likely_patch_among_the_best_overlaps():
    found = found_of(
        [[0.1, 0.1, 0.4, 0.4], [0.12, 0.1, 0.4, 0.4], [0.6, 0.6, 0.3, 0.3]],
        [0.2, 0.8, 0.9],
        [[1, 0], [0, 1], [0.6, 0.8]],
    )
    np.testing.assert_allclose(_owl.query_embedding(found, [0.1, 0.1, 0.4, 0.4]), [0, 1])


def test_the_fake_network_gives_a_box_an_objectness_and_a_unit_vector_per_patch():
    rgb = np.full((48, 64, 3), 128, dtype=np.uint8)
    rgb[8:32, 8:32] = (250, 40, 40)
    found = _owl.FakeOwl({}).patches(rgb)
    count = _owl.FAKE_GRID**2
    assert found["boxes"].shape == (count, 4) and found["objectness"].shape == (count,)
    np.testing.assert_allclose(np.linalg.norm(found["vectors"], axis=1), 1.0, atol=1e-5)
    assert (
        float(found["boxes"].min()) >= 0.0
        and float((found["boxes"][:, :2] + found["boxes"][:, 2:]).max()) <= 1
    )
    assert int(np.argmax(found["objectness"])) // _owl.FAKE_GRID < 4  # the red square is in the top half


def test_a_fake_text_vector_is_a_unit_vector_that_ignores_case_and_outer_spaces():
    vector = _owl.fake_text_vector(" Cat ")
    assert vector.shape == (4,) and abs(float(np.linalg.norm(vector)) - 1.0) < 1e-5
    np.testing.assert_array_equal(vector, _owl.fake_text_vector("cat"))
    assert not np.allclose(vector, _owl.fake_text_vector("dog"))


def test_sigmoid_maps_logits_between_zero_and_one():
    np.testing.assert_allclose(_owl.sigmoid(np.asarray([-50.0, 0.0, 50.0])), [0.0, 0.5, 1.0], atol=1e-6)


def test_the_fake_network_scores_every_patch_against_every_text():
    fake = _owl.FakeOwl({})
    queries = fake.text_queries(["cat", "dog"])
    found = fake.text_patches(np.full((48, 64, 3), 128, dtype=np.uint8), queries)
    assert queries.shape == (2, 4) and found["scores"].shape == (_owl.FAKE_GRID**2, 2)
    assert found["boxes"].shape == (_owl.FAKE_GRID**2, 4)
    assert float(found["scores"].min()) >= 0.0 and float(found["scores"].max()) <= 1.0


class SpyTokenizer:
    """A tokenizer that pads every text to the asked length with its text length as the first id."""

    def __call__(self, texts, padding, max_length, truncation):
        assert padding == "max_length" and truncation is True
        ids = [[len(text)] + [0] * (max_length - 1) for text in texts]
        return {"input_ids": ids, "attention_mask": [[1] + [0] * (max_length - 1) for _ in texts]}


def test_tokenize_gives_ids_and_a_mask_of_the_text_length_of_owlv2():
    ids, mask = _owl.tokenize(SpyTokenizer(), ["a cat", "dog"])
    assert ids.shape == mask.shape == (2, _owl.TEXT_TOKENS) and ids.dtype == np.int64
    assert ids[:, 0].tolist() == [5, 3] and mask.sum() == 2


class FakeOwlNet:
    """Stands in for ``Owlv2ForObjectDetection``: it tells whether it got its initial weights."""

    def __init__(self, config):
        self.initialised = not SKIPPING

    def load_state_dict(self, state):
        self.state = state

    def eval(self):
        return self

    def to(self, device):
        return self


SKIPPING: list[bool] = []


@contextmanager
def no_init_weights():
    SKIPPING.append(True)
    try:
        yield
    finally:
        SKIPPING.clear()


def test_the_network_is_built_without_its_random_initial_weights_unless_they_are_the_test(
    tmp_path, monkeypatch
):
    weights = tmp_path / "model.safetensors"
    weights.write_bytes(b"x")
    fakes = {
        "torch": SimpleNamespace(manual_seed=lambda seed: None),
        "transformers": SimpleNamespace(Owlv2ForObjectDetection=FakeOwlNet, Owlv2Config=lambda **kw: kw),
        "transformers.initialization": SimpleNamespace(no_init_weights=no_init_weights),
        "safetensors.torch": SimpleNamespace(load_file=lambda path: {"w": path}),
    }
    for name, module in fakes.items():
        monkeypatch.setitem(sys.modules, name, module)
    loaded = _owl.OwlAdapter({"component": {"detector": {"weights": str(weights)}}})
    loaded.load()
    assert not loaded.model.initialised and loaded.model.state == {"w": str(weights)}
    random = _owl.OwlAdapter({"test": {"random_weights": True}})
    random.load()
    assert random.model.initialised
