"""The text tower of TIPS (needs ``torch``; skipped otherwise)."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
tips_text = pytest.importorskip("continuous_learning.ml.workers._tips_text")

pytestmark = pytest.mark.ml


def test_the_vector_of_a_text_does_not_depend_on_its_padding():
    torch.manual_seed(0)
    tower = tips_text.build_text_tower("S", None)
    short = torch.zeros((1, 8), dtype=torch.int64)
    short[0, :3] = torch.tensor([5, 9, 7])
    long = torch.zeros((1, 64), dtype=torch.int64)
    long[0, :3] = torch.tensor([5, 9, 7])
    with torch.no_grad():
        assert torch.allclose(tower(short), tower(long), atol=1e-5)
        assert tower(long).shape == (1, 384)


def test_a_checkpoint_loads_with_its_scalars_left_out(tmp_path):
    torch.manual_seed(1)
    source = tips_text.build_text_tower("S", None)
    arrays = {name: value.numpy() for name, value in source.state_dict().items()}
    path = tmp_path / "text.npz"
    np.savez(path, temperature=np.array(0.01), **arrays)
    loaded = tips_text.build_text_tower("S", path)
    ids = torch.tensor([[5, 6, 0, 0]])
    with torch.no_grad():
        assert torch.equal(loaded(ids), source(ids))


def test_texts_are_lower_cased_cut_at_64_tokens_and_padded_with_zero(bpe_model):
    model = tips_text.load_tokenizer(bpe_model)
    ids = tips_text.tokenize(model, ["AB", "ab " * 100])
    assert ids.shape == (2, tips_text.MAX_TOKENS) and ids.dtype == torch.int64
    assert ids[0, :2].tolist() == [11, 0] and int((ids[1] != 0).sum()) == tips_text.MAX_TOKENS


def test_the_positions_are_sines_then_cosines():
    signal = tips_text.positions(3, 5)
    assert signal.shape == (1, 3, 5)
    assert torch.allclose(signal[0, 0], torch.tensor([0.0, 0.0, 1.0, 1.0, 0.0]))
