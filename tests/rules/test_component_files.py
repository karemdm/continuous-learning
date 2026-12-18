"""Every in-tree component file follows the contract: pinned weights only, and its worker is isolated."""

from continuous_learning.ml.catalog.components import COMPONENTS_DIR, ML_DIR, Components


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


def test_samhq_is_a_valid_segmenter_with_four_pinned_variants_of_one_open_repository():
    component = Components().get("samhq")
    assert component.kind == "segmenter" and component.extra == "samhq"
    assert tuple(component.requires) == ("torch", "segment_anything_hq")
    assert component.licence["verified"] is True and component.licence["code"] == "Apache-2.0"
    assert [variant.id for variant in component.variants] == ["tiny", "base", "large", "huge"]
    for variant in component.variants:
        assert variant.weights.repo == "lkeab/hq-sam" and variant.weights.licence == "Apache-2.0"
        assert len(variant.weights.revision) == 40 and variant.weights.file.startswith("sam_hq_vit_")
    assert component.default_variant("cpu").id == "tiny" and component.default_variant("cuda").id == "base"


def test_mobilesam_is_a_valid_segmenter_with_one_pinned_variant():
    component = Components().get("mobilesam")
    assert component.kind == "segmenter" and component.extra == "mobilesam"
    assert component.requires == ["torch", "mobile_sam"] or tuple(component.requires) == (
        "torch",
        "mobile_sam",
    )
    assert component.preprocessing["size"] == 1024 and component.preprocessing["resize"] == "pad"
    assert component.licence["verified"] is True and component.licence["code"] == "Apache-2.0"
    [variant] = component.variants
    assert variant.id == "vit_t" and variant.weights.file == "mobile_sam.pt" and variant.params_m == 9.66
    assert variant.weights.bytes == 40728226 and variant.weights.licence == "MIT"
    assert component.default_variant("cpu") is variant and component.default_variant("cuda") is variant


def test_no_component_licence_shows_a_review_placeholder():
    for component in Components().components.values():
        texts = [str(value) for value in component.licence.values()]
        texts += [variant.weights.licence for variant in component.variants if variant.weights]
        assert not any("[" in text for text in texts), component.id
