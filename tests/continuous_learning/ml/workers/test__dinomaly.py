"""The decoder and the losses of the Dinomaly worker. Marked ``ml``: skipped without torch and timm."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("timm")

from continuous_learning.ml.workers import _dinomaly  # noqa: E402

pytestmark = pytest.mark.ml


def tokens(batch=2, patches=16, dim=64, layers=8, seed=0):
    generator = torch.Generator().manual_seed(seed)
    return [torch.randn(batch, patches, dim, generator=generator) for _ in range(layers)]


def test_the_decoder_gives_one_set_of_tokens_per_layer():
    decoder = _dinomaly.Reconstructor(64).eval()
    encoded = tokens()
    with torch.inference_mode():
        decoded = decoder(encoded)
    assert len(decoded) == 8 and all(tuple(item.shape) == (2, 16, 64) for item in decoded)


def test_the_distance_is_zero_for_identical_tokens_and_grows_when_they_differ():
    encoded = tokens()
    same = _dinomaly.distances(encoded, list(reversed(encoded)))
    assert tuple(same.shape) == (2, 2, 16) and float(same.abs().max()) < 1e-5
    other = _dinomaly.distances(encoded, tokens(seed=1))
    assert float(other.mean()) > 0.5


def test_the_maps_are_on_the_patch_grid():
    encoded = tokens()
    decoded = tokens(seed=2)
    assert tuple(_dinomaly.maps(encoded, decoded, 4).shape) == (2, 4, 4)


def test_the_loss_weighs_the_well_rebuilt_patches_down_and_can_be_trained():
    encoded = tokens()
    decoder = _dinomaly.Reconstructor(64)
    value = _dinomaly.loss(encoded, decoder(encoded))
    assert value.ndim == 0 and float(value) > 0
    value.backward()
    assert all(parameter.grad is not None for parameter in decoder.parameters())
    assert _dinomaly.loss(encoded, list(reversed(encoded))).item() == pytest.approx(0.0, abs=1e-5)
