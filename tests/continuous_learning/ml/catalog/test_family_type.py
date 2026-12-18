import pytest

from continuous_learning.core.errors_ml import FamilyNotFound, FamilyNotOfType
from continuous_learning.ml.catalog.families import Families
from continuous_learning.ml.catalog.family_type import check_family_type, default_trainer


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
