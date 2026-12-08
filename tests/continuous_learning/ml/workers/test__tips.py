"""The TIPS image tower of the backbone worker: shapes, position embeddings and loading a ``*_vision.npz``
file (needs ``torch``; skipped otherwise). A very small shape stands in for the published sizes."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
tips = pytest.importorskip("continuous_learning.ml.workers._tips")

pytestmark = pytest.mark.ml

GRID = 4
DIM = 8
PATCH = tips.PATCH_SIZE


@pytest.fixture
def tiny(monkeypatch):
    monkeypatch.setitem(tips.SHAPES, "vit_tiny", (DIM, 2, 2))
    return "vit_tiny"


def test_the_tower_gives_one_vector_per_image_for_any_size_that_is_a_multiple_of_the_patch(tiny):
    tower = tips.build_image_tower(tiny, GRID, None)
    assert not tower.training
    for side in (GRID, GRID * 2, GRID - 1):
        image = torch.rand(2, 3, side * PATCH, side * PATCH)
        with torch.inference_mode():
            assert tower(image).shape == (2, DIM)


def test_position_embeddings_keep_the_class_row_and_resample_the_grid(tiny):
    tower = tips.build_image_tower(tiny, GRID, None)
    with torch.no_grad():
        tower.pos_embed.copy_(
            torch.arange(tower.pos_embed.numel(), dtype=torch.float32).reshape(tower.pos_embed.shape)
        )
        assert torch.equal(tower.position_embeddings(GRID), tower.pos_embed)
        bigger = tower.position_embeddings(GRID * 2)
    assert bigger.shape == (1, 1 + (GRID * 2) ** 2, DIM)
    assert torch.equal(bigger[:, :1], tower.pos_embed[:, :1])


def test_a_vision_npz_loads_exactly_and_its_grid_decides_the_position_embeddings(tiny, tmp_path):
    source = tips.build_image_tower(tiny, GRID, None)
    path = tmp_path / "tips_vision.npz"
    np.savez(path, **{name: value.detach().numpy() for name, value in source.state_dict().items()})
    loaded = tips.build_image_tower(tiny, 99, path)  # the grid argument is for random weights only
    assert loaded.grid == GRID
    image = torch.rand(1, 3, GRID * PATCH, GRID * PATCH)
    with torch.inference_mode():
        assert torch.allclose(source(image), loaded(image), atol=1e-6)


def test_a_checkpoint_of_another_shape_is_refused(tiny, tmp_path):
    other = tips.ImageTower(tiny, GRID)
    arrays = {name: value.detach().numpy() for name, value in other.state_dict().items()}
    del arrays["blocks.1.ls1.gamma"]
    path = tmp_path / "tips_vision.npz"
    np.savez(path, **arrays)
    with pytest.raises(RuntimeError):
        tips.build_image_tower(tiny, GRID, path)
