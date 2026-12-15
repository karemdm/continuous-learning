import pytest

from continuous_learning.core.errors_ml import FamilyNotFound, FamilyNotMemory
from continuous_learning.ml.catalog.families import Families
from continuous_learning.ml.learning.memory_family import MemoryFamily, memory_family


def test_a_memory_family_names_its_backbone_and_refuses_what_does_not_learn_from_examples():
    catalogue = Families()
    assert memory_family(catalogue, "cls-memory-dinov2") == MemoryFamily("cls-memory-dinov2", 1, "dinov2")
    assert memory_family(catalogue, "cls-memory-siglip2") == MemoryFamily("cls-memory-siglip2", 1, "siglip2")
    assert memory_family(catalogue, "cls-memory-siglip2", "fakenet").component == "fakenet"
    assert memory_family(catalogue, "cls-memory-timm") == MemoryFamily("cls-memory-timm", 1, "convnext")
    assert memory_family(catalogue, "cls-memory-timm", variant_id="efficientnet-b0") == MemoryFamily(
        "cls-memory-timm", 1, "efficientnet", "b0"
    )
    assert memory_family(catalogue, "cls-memory-timm", variant_id="convnext-t").variant == "tiny"
    # a variant of the backbone itself (the families whose variants name no component) passes as it is
    assert memory_family(catalogue, "cls-memory-dinov2", variant_id="vitb14") == MemoryFamily(
        "cls-memory-dinov2", 1, "dinov2", "vitb14"
    )
    # the licence block rides along for the card (issue #1550)
    assert memory_family(catalogue, "cls-memory-dinov2").licence == catalogue.get("cls-memory-dinov2").licence
    with pytest.raises(FamilyNotMemory):
        memory_family(catalogue, "cls-finetune-timm")
    with pytest.raises(FamilyNotFound):
        memory_family(catalogue, "cls-memory-nothing")
