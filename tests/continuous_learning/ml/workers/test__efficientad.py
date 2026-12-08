"""The networks and the losses of the EfficientAD worker. Marked ``ml``: skipped without torch."""

import pytest

torch = pytest.importorskip("torch")

from continuous_learning.ml.workers import _efficientad  # noqa: E402

pytestmark = pytest.mark.ml


@pytest.mark.parametrize("model", ["small", "medium"])
def test_a_pdn_gives_a_64_by_64_map_of_the_asked_channels(model):
    image = torch.zeros(1, 3, 256, 256)
    with torch.inference_mode():
        assert tuple(_efficientad.pdn(model).eval()(image).shape) == (1, 384, 64, 64)
        assert tuple(_efficientad.pdn(model, 768).eval()(image).shape) == (1, 768, 64, 64)


def test_an_unknown_pdn_is_refused():
    with pytest.raises(ValueError):
        _efficientad.pdn("large")


def test_the_layers_are_named_as_in_the_files_of_the_authors():
    assert [name for name, _ in _efficientad.pdn("small").named_parameters()][:2] == [
        "conv1.weight",
        "conv1.bias",
    ]
    assert "conv6.weight" in dict(_efficientad.pdn("medium").named_parameters())


def test_the_autoencoder_rebuilds_the_grid_of_the_teacher():
    with torch.inference_mode():
        output = _efficientad.autoencoder().eval()(torch.zeros(1, 3, 256, 256))
    assert tuple(output.shape) == (1, 384, 64, 64)


def test_the_hard_loss_is_the_distance_of_the_hardest_elements():
    teacher = torch.zeros(1, 2, 100, 100)
    student = torch.zeros(1, 2, 100, 100)
    student[0, 0, 0, :40] = 2.0
    assert _efficientad.hard_loss(teacher, student).item() == pytest.approx(4.0)
    assert _efficientad.hard_loss(teacher, teacher).item() == 0.0


def test_the_two_maps_are_the_student_against_the_teacher_and_against_the_autoencoder():
    teacher = torch.zeros(1, 2, 3, 3)
    student = torch.cat([torch.ones(1, 2, 3, 3), torch.zeros(1, 2, 3, 3)], dim=1)
    ae = torch.zeros(1, 2, 3, 3)
    local, logical = _efficientad.maps(teacher, student, ae)
    assert tuple(local.shape) == (1, 3, 3) and float(local.mean()) == 1.0 and float(logical.mean()) == 0.0
