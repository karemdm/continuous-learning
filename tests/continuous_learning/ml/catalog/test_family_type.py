import pytest

from continuous_learning.core.errors_ml import FamilyNotFound, FamilyNotOfType
from continuous_learning.ml.catalog.families import Families
from continuous_learning.ml.catalog.family_type import check_family_type, default_family, default_trainer
from continuous_learning.ml.detection.choice import is_detector
from continuous_learning.ml.envs.devices import Device, Probe
from continuous_learning.ml.segmentation.state import is_segmenter


def test_each_type_trains_with_a_family_of_its_own_by_default():
    catalogue = Families()
    for annotation_type in ("classification", "detection", "segmentation"):
        family = default_trainer(annotation_type)
        check_family_type(catalogue, family, annotation_type)  # never a family of another type
        assert catalogue.get(family).functionality == annotation_type


def test_a_family_of_another_type_is_refused_with_the_families_of_the_type():
    catalogue = Families()
    with pytest.raises(FamilyNotOfType) as caught:
        check_family_type(catalogue, "det-matching-ntt", "classification")
    params = caught.value.params
    assert (params["family"], params["type"]) == ("det-matching-ntt", "classification")
    assert "cls-memory-dinov2" in params["families"] and "fake" not in params["families"]
    with pytest.raises(FamilyNotOfType):
        check_family_type(catalogue, "cls-finetune-timm", "detection")
    with pytest.raises(FamilyNotFound):
        check_family_type(catalogue, "nope", "detection")


def pick(modules, annotation_type="detection", derived=False):
    probe = Probe(python="p", ok=True, devices=(Device("cpu", "cpu", "x86", None, 8),), modules=modules)
    trains = is_detector if annotation_type == "detection" else is_segmenter
    return default_family(Families(), probe, annotation_type, derived, trains)


def test_the_default_family_is_the_first_that_can_train_as_installed():
    everything = {name: "1" for family in Families().select() for name in family.requires}
    assert pick(everything) == "det-matching-ntt"  # recommended on the device and installed
    assert pick({**everything, "sam2": None}) == "det-finetune-rfdetr"  # the recommended one lost its extra
    assert pick({"torch": "1", "torchvision": "1", "scipy": "1", "safetensors": "1"}) == "det-finetune-deimv2"
    assert pick({"torch": "1", "scipy": "1"}) == "det-matching-ntt"  # none can train: the training says why


def test_the_family_that_derives_boxes_is_taken_only_with_a_region_model_to_read():
    everything = {name: "1" for family in Families().select() for name in family.requires}
    assert pick(everything, derived=True) == "det-derived-regions"
    assert pick({"numpy": "1"}) != "det-derived-regions"  # never by itself: it learns nothing
    assert pick(everything, "segmentation").startswith("sem-matching-")
