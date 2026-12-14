"""The text worker (needs ``torch``; the OpenCLIP part is replaced by a fake)."""

import importlib
import types

import numpy as np
import pytest

from continuous_learning.ml.core.runner import RUN_SCRIPT

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.ml


class Session:
    def __init__(self):
        self.seen = []

    def progress(self, phase, done, total):
        self.seen.append((phase, done, total))


class FakeNetwork:
    """An OpenCLIP network in small: a text side that gives the token ids as vectors."""

    visual = "image tower"

    def to(self, device):
        return self

    def encode_text(self, ids):
        return ids.float()


@pytest.fixture
def worker(monkeypatch):
    monkeypatch.syspath_prepend(str(RUN_SCRIPT.parent))
    return importlib.import_module("text_tower")  # a script: its neighbours are imported by their names


def spec(tmp_path, **component):
    return {
        "device": "cpu",
        "threads": 1,
        "test": {"random_weights": True},
        "component": {"model": "S", "context": 64, **component},
        "inputs": {
            "texts": ["a b", "c"],
            "vectors": str(tmp_path / "t.npy"),
            "head": str(tmp_path / "h.npy"),
        },
    }


def test_tips_texts_become_normalised_vectors(worker, tmp_path, bpe_model):
    family = worker.Family(spec(tmp_path, loader="tips", tokenizer=str(bpe_model), weights="ignored"))
    session = Session()
    result = family.encode_text(session)
    vectors = np.load(tmp_path / "t.npy")
    assert vectors.shape == (2, 384) and np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5)
    assert result["count"] == 2 and result["dim"] == 384 and result["head"] is False
    assert not (tmp_path / "h.npy").exists() and session.seen == [
        ("encode_text", 0, 1),
        ("encode_text", 1, 1),
    ]


def test_an_open_clip_network_also_writes_the_image_projection_when_it_has_one(worker, tmp_path, monkeypatch):
    fake = types.SimpleNamespace(
        build=lambda name, weights: FakeNetwork(),
        image_head=lambda network: np.eye(2, 3, dtype=np.float32),
        tokenizer=lambda name, path, context: lambda texts: torch.tensor([[3.0, 4.0]] * len(texts)),
    )
    monkeypatch.setattr(worker.importlib, "import_module", lambda name: fake)
    result = worker.Family(spec(tmp_path, loader="open_clip", model="PE-Core-S-16-384")).encode_text(
        Session()
    )
    assert result["head"] is True and result["dim"] == 2
    assert np.allclose(np.load(tmp_path / "t.npy"), [[0.6, 0.8], [0.6, 0.8]])
    assert np.array_equal(np.load(tmp_path / "h.npy"), np.eye(2, 3))
