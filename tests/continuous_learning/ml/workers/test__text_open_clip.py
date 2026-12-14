"""The OpenCLIP text tower of the text worker (needs ``torch``, ``open_clip`` and ``transformers``)."""

import importlib

import numpy as np
import pytest

from continuous_learning.ml.core.runner import RUN_SCRIPT

torch = pytest.importorskip("torch")
pytest.importorskip("open_clip")
pytest.importorskip("transformers")
tokenizers = pytest.importorskip("tokenizers")

pytestmark = pytest.mark.ml

WORDS = {"<pad>": 0, "</s>": 1, "<unk>": 2, "a": 3, "red": 4, "rose": 5}


@pytest.fixture
def clip(monkeypatch):
    monkeypatch.syspath_prepend(str(RUN_SCRIPT.parent))
    return importlib.import_module("_text_open_clip")


def write_tokenizer(path):
    """A word-level ``tokenizer.json`` that ends each text with ``</s>``, like the SigLIP 2 file does."""
    tokenizer = tokenizers.Tokenizer(tokenizers.models.WordLevel(WORDS, unk_token="<unk>"))
    tokenizer.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    tokenizer.post_processor = tokenizers.processors.TemplateProcessing(
        single="$A </s>", special_tokens=[("</s>", 1)]
    )
    tokenizer.save(str(path))
    return path


class Visual(torch.nn.Module):
    def __init__(self, head):
        super().__init__()
        self.trunk = torch.nn.Module()
        self.trunk.head = head


def test_a_hub_tokenizer_cleans_cuts_keeping_the_end_token_and_pads(clip, tmp_path):
    tokenize = clip.HubTokenizer(write_tokenizer(tmp_path / "tokenizer.json"), context=4)
    ids = tokenize(["A, Red   rose!", "a red rose a red"])
    assert ids.dtype == torch.int64 and ids.tolist() == [[3, 4, 5, 1], [3, 4, 5, 1]]
    assert tokenize(["rose"]).tolist() == [[5, 1, 0, 0]]


def test_the_image_projection_is_read_only_when_the_image_tower_ends_with_one(clip):
    linear = torch.nn.Linear(3, 2, bias=False)
    with_head = type("Model", (), {"visual": Visual(linear)})()
    head = clip.image_head(with_head)
    assert isinstance(head, np.ndarray) and head.shape == (2, 3) and head.dtype == np.float32
    assert clip.image_head(type("Model", (), {"visual": Visual(torch.nn.Identity())})()) is None


def test_the_clip_tokenizer_comes_from_open_clip_when_there_is_no_file(clip, monkeypatch):
    calls = []
    monkeypatch.setattr(
        clip.open_clip, "get_tokenizer", lambda name, context_length: calls.append((name, context_length))
    )
    clip.tokenizer("PE-Core-S-16-384", None, 32)
    assert calls == [("PE-Core-S-16-384", 32)]


def test_a_network_is_built_from_its_name_and_loads_the_checkpoint(clip, monkeypatch, tmp_path):
    source = torch.nn.Linear(2, 2)
    path = tmp_path / "model.bin"
    torch.save(source.state_dict(), path)
    monkeypatch.setattr(clip.open_clip, "create_model", lambda name, pretrained=None: torch.nn.Linear(2, 2))
    built = clip.build("ViT-B-16-SigLIP2", path)
    assert not built.training and torch.equal(built.weight, source.weight)
