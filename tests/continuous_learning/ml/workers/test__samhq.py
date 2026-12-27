"""The SAM-HQ adapter: the glue to the ``segment_anything_hq`` package with stand-ins, and the real network
with random weights (needs ``torch`` and ``segment_anything_hq``; skipped otherwise)."""

import sys
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest

from continuous_learning.ml.workers import _samhq as hq

HEIGHT, WIDTH = 40, 60


class Tensor:
    """A NumPy array with the few methods of a torch tensor the adapter calls."""

    device = "cpu"

    def __init__(self, array):
        self.array = np.asarray(array)
        self.shape = self.array.shape

    def to(self, *_args, **_kwargs):
        return self

    def float(self):
        return Tensor(self.array.astype(np.float32))

    def cpu(self):
        return self

    def numpy(self):
        return self.array

    def __getitem__(self, key):
        return Tensor(self.array[key])


class StandInPredictor:
    """The few things of ``SamPredictor`` the adapter uses, on NumPy."""

    device = "cpu"

    def __init__(self, network):
        self.network = network
        self.transform = SimpleNamespace(
            get_preprocess_shape=lambda height, width, side: (side * height // max(height, width), side),
            apply_coords_torch=lambda coords, hw: coords,
        )
        self.features = None
        self.interm_features = []
        self.original_size = None
        self.input_size = None
        self.seen = None

    def set_image(self, rgb):
        self.features = Tensor(np.full((1, 256, 4, 4), rgb.mean(), dtype=np.float32))
        self.interm_features = [Tensor(np.ones((1, 4, 4, 8), dtype=np.float32))]

    def predict(self, point_coords, point_labels, box, multimask_output):
        self.seen = (self.features.shape, len(self.interm_features), self.input_size, self.original_size)
        count = 3 if multimask_output else 1
        height, width = self.original_size
        return np.ones((count, height, width), dtype=bool), np.full(count, 0.9), None

    def predict_torch(self, coords, labels, multimask_output, return_logits):
        count = coords.shape[0]
        return None, Tensor(np.full((count, 3), 0.8)), Tensor(np.zeros((count, 3, 256, 256)))


def stand_ins(monkeypatch):
    """Put the stand-ins of torch and the SAM-HQ package where the adapter imports them."""
    torch = SimpleNamespace(
        inference_mode=nullcontext,
        manual_seed=lambda seed: None,
        set_num_threads=lambda count: None,
        from_numpy=Tensor,
        as_tensor=lambda array, dtype=None, device=None: Tensor(array),
        ones=lambda count, dtype=None, device=None: Tensor(np.ones(count, dtype=np.int32)),
        load=lambda path, map_location=None, weights_only=False: {"w": 1} if weights_only else 1 / 0,
        float32="float32",
        int="int",
    )

    def build(checkpoint=None):
        return SimpleNamespace(
            to=lambda device: None,
            eval=lambda: None,
            checkpoint=checkpoint,
            load_state_dict=lambda state, strict: SimpleNamespace(missing_keys=[]),
        )

    package = SimpleNamespace(sam_model_registry={"vit_tiny": build}, SamPredictor=StandInPredictor)
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "segment_anything_hq", package)


def test_the_adapter_stores_the_image_embedding_and_the_early_features_and_decodes_on_them(
    tmp_path, monkeypatch
):
    stand_ins(monkeypatch)
    weights = tmp_path / "w.pth"
    weights.write_bytes(b"x")
    network = hq.SamHqAdapter(
        {"component": {"model": "vit_tiny", "weights": str(weights)}, "device": "cpu", "threads": 2}
    )
    network.load()
    arrays = network.encode(np.full((40, 60, 3), 100, dtype=np.uint8))
    assert sorted(arrays) == ["image_embed", "interm0"] and arrays["image_embed"].shape == (1, 256, 4, 4)
    point = np.asarray([[10, 20]], dtype=np.float32)
    masks, scores = network.decode(arrays, (40, 60), point, np.ones(1, dtype=np.int32), None, True)
    assert masks.shape == (3, 40, 60) and masks.dtype == bool and scores.shape == (3,)
    assert network.predictor.seen == ((1, 256, 4, 4), 1, (40 * 1024 // 60, 1024), (40, 60))
    box = np.asarray([0, 0, 5, 5], dtype=np.float32)
    single, _ = network.decode(
        arrays, (40, 60), np.zeros((0, 2), np.float32), np.zeros(0, np.int32), box, False
    )
    assert single.shape == (1, 40, 60)
    monkeypatch.setattr(hq._sam_predict, "over_image", lambda low, size: low)
    logits, found = network.decode_points(arrays, (40, 60), np.asarray([[10, 20], [30, 5]], dtype=np.float32))
    assert logits.shape == (2, 3, 256, 256) and found.shape == (2, 3)


def test_the_adapter_refuses_a_missing_weights_file_and_builds_without_one_for_the_tests(
    tmp_path, monkeypatch
):
    stand_ins(monkeypatch)
    missing = hq.SamHqAdapter({"component": {"model": "vit_tiny", "weights": str(tmp_path / "none.pth")}})
    with pytest.raises(FileNotFoundError):
        missing.load()
    blank = hq.SamHqAdapter({"component": {"model": "vit_tiny"}, "test": {"random_weights": True}})
    blank.load()
    assert blank.predictor.network.checkpoint is None


def test_the_adapter_refuses_weights_that_do_not_fit_the_network(tmp_path, monkeypatch):
    stand_ins(monkeypatch)
    package = sys.modules["segment_anything_hq"]
    build = package.sam_model_registry["vit_tiny"]

    def broken(checkpoint=None):
        network = build(checkpoint)
        network.load_state_dict = lambda state, strict: SimpleNamespace(missing_keys=["a", "b"])
        return network

    package.sam_model_registry["vit_tiny"] = broken
    weights = tmp_path / "w.pth"
    weights.write_bytes(b"x")
    network = hq.SamHqAdapter({"component": {"model": "vit_tiny", "weights": str(weights)}})
    with pytest.raises(ValueError, match="2 keys missing"):
        network.load()


@pytest.fixture(scope="module")
def real():
    pytest.importorskip("torch")
    pytest.importorskip("segment_anything_hq")
    spec = {"component": {"id": "samhq", "model": "vit_tiny"}, "test": {"random_weights": True}}
    built = hq.SamHqAdapter(spec)
    built.load()
    return built


@pytest.mark.ml
def test_the_real_network_with_random_weights_keeps_the_contract(real):
    picture = np.random.default_rng(0).integers(0, 256, (HEIGHT, WIDTH, 3), dtype=np.uint8)
    features = real.encode(picture)
    assert features["image_embed"].shape == (1, 256, 64, 64) and "interm0" in features
    point = np.asarray([[10.0, 20.0]], dtype=np.float32)
    masks, scores = real.decode(features, (HEIGHT, WIDTH), point, np.ones(1, dtype=np.int32), None, True)
    assert masks.shape[1:] == (HEIGHT, WIDTH) and masks.dtype == bool and scores.shape[0] == masks.shape[0]
    coords = np.asarray([[10.0, 10.0], [50.0, 30.0]], dtype=np.float32)
    logits, found = real.decode_points(features, (HEIGHT, WIDTH), coords)
    assert logits.shape == (2, 1, 256, 256) and found.shape == (2, 1)  # the HQ decoder gives one mask
