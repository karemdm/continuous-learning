"""The OpenCLIP image tower of the backbone worker: reading a checkpoint and keeping the image tower only
(needs ``torch``, ``safetensors`` and ``open_clip``; skipped otherwise)."""

import pytest

torch = pytest.importorskip("torch")
safetensors_torch = pytest.importorskip("safetensors.torch")
openclip = pytest.importorskip("continuous_learning.ml.workers._openclip")

pytestmark = pytest.mark.ml

DIM = 4


class FakeClip(torch.nn.Module):
    """An OpenCLIP model in small: an image tower and a text tower."""

    def __init__(self):
        super().__init__()
        self.visual = torch.nn.Linear(DIM, 2)
        self.transformer = torch.nn.Linear(DIM, 3)


def checkpoint():
    torch.manual_seed(0)
    return FakeClip().state_dict()


def test_a_bin_checkpoint_is_read_as_tensors_without_a_wrapper_or_a_parallel_prefix(tmp_path):
    state = checkpoint()
    plain = tmp_path / "plain.bin"
    wrapped = tmp_path / "wrapped.bin"
    torch.save(state, plain)
    torch.save({"state_dict": {f"module.{name}": value for name, value in state.items()}}, wrapped)
    for path in (plain, wrapped):
        read = openclip.read_state(path)
        assert list(read) == list(state)
        assert all(torch.equal(read[name], state[name]) for name in state)


def test_a_safetensors_checkpoint_is_read(tmp_path):
    state = checkpoint()
    path = tmp_path / "model.safetensors"
    safetensors_torch.save_file({name: value.contiguous() for name, value in state.items()}, str(path))
    read = openclip.read_state(path)
    assert all(torch.equal(read[name], state[name]) for name in state)


def test_a_checkpoint_with_code_in_it_is_refused(tmp_path):
    path = tmp_path / "unsafe.bin"
    torch.save({"weights": FakeClip()}, path)  # a pickled module, not tensors
    with pytest.raises(Exception, match="weights_only|Unsupported|pickle"):
        openclip.read_state(path)


def test_only_the_image_tower_is_kept_and_it_carries_the_checkpoint_weights(tmp_path, monkeypatch):
    monkeypatch.setattr(openclip.open_clip, "create_model", lambda name, pretrained=None: FakeClip())
    path = tmp_path / "model.bin"
    state = checkpoint()
    torch.save(state, path)
    tower = openclip.build_image_tower("ViT-Fake", path)
    assert isinstance(tower, torch.nn.Linear) and not tower.training
    assert torch.equal(tower.weight, state["visual.weight"])
    random = openclip.build_image_tower("ViT-Fake", None)
    assert random.weight.shape == (2, DIM)
