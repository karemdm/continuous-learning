"""Every in-tree component file follows the contract: pinned weights only, and its worker is isolated."""

from continuous_learning.ml.components import COMPONENTS_DIR, ML_DIR, Components


def test_every_component_file_validates_with_pinned_weights():
    catalogue = Components()
    assert catalogue.damaged == {}
    assert "dinov2" in catalogue.components
    for component in catalogue.components.values():
        assert component.worker.is_relative_to(ML_DIR / "workers")
        for variant in component.variants:
            weights = variant.weights
            assert weights is not None, f"{component.id}:{variant.id} has no pinned weights"
            assert weights.licence and weights.bytes > 0
    assert sorted(path.stem for path in COMPONENTS_DIR.glob("*.json")) == sorted(catalogue.components)


def test_sam21_is_a_valid_segmenter_with_four_pinned_variants():
    component = Components().get("sam21")
    assert component.kind == "segmenter" and component.extra == "sam"
    assert [variant.id for variant in component.variants] == ["tiny", "small", "base_plus", "large"]
    assert component.preprocessing["size"] == 1024 and component.licence["verified"] is True
    for variant in component.variants:
        assert variant.weights.repo.startswith("facebook/sam2.1-hiera-")
        assert variant.weights.licence == "Apache-2.0" and variant.weights.file.endswith(".pt")
    assert component.default_variant("cpu").id == "tiny" and component.default_variant("cuda").id == "small"
