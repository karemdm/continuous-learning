"""Every in-tree family manifest follows the contract (docs/models/README.md section 2)."""

import json
from collections import Counter

from continuous_learning.ml.catalog.components import Components
from continuous_learning.ml.catalog.families import FAMILIES_DIR, GROUPS, MANIFEST_FILE, Families

VARIANT_KEYS = {
    "id",
    "label",
    "params_m",
    "default_for",
    "component_variant",
    "component_variants",
    "extra_components",
}
ONE_BACKBONE = {
    "classification",
    "anomaly",
}  # trained and read by finetune.py / anomaly/learn.py: one `component:variant`


def test_every_family_folder_has_a_manifest():
    folders = [path for path in FAMILIES_DIR.iterdir() if path.is_dir() and not path.name.startswith("_")]
    assert folders, "no family folder found"
    assert all((folder / MANIFEST_FILE).is_file() for folder in folders)


def test_every_manifest_validates():
    catalogue = Families()
    assert catalogue.damaged == []
    assert "fake-memory" in catalogue.families


def test_every_manifest_names_its_group():
    for folder in FAMILIES_DIR.iterdir():
        if folder.is_dir() and not folder.name.startswith("_"):
            data = json.loads((folder / MANIFEST_FILE).read_text(encoding="utf-8"))
            assert data.get("group") in GROUPS, folder.name


def test_one_recommended_family_per_functionality_and_device_never_research_only_or_gated():
    catalogue = Families()
    picks = Counter(
        (family.functionality, kind)
        for family in catalogue.families.values()
        for kind in family.recommended_for
    )
    assert picks and max(picks.values()) == 1
    for family in catalogue.families.values():
        if family.recommended_for:
            assert not family.licence.get("research_only") and not family.licence.get("gated"), family.id


def test_a_recommended_family_is_never_experimental():
    for family in Families().families.values():
        if family.recommended_for:
            assert family.maturity != "experimental", family.id


def manifest_variants():
    for folder in sorted(FAMILIES_DIR.iterdir()):
        if folder.is_dir() and not folder.name.startswith("_"):
            data = json.loads((folder / MANIFEST_FILE).read_text(encoding="utf-8"))
            for variant in data["variants"]:
                yield data, variant


def test_a_variant_has_only_the_keys_the_code_reads():
    for data, variant in manifest_variants():
        assert set(variant) <= VARIANT_KEYS, (data["id"], set(variant) - VARIANT_KEYS)


def test_the_backbone_of_a_variant_is_named_the_way_its_kind_of_family_reads_it():
    components = Components()
    for data, variant in manifest_variants():
        one = data["functionality"] in ONE_BACKBONE
        where = (data["id"], variant["id"])
        assert ("component_variants" not in variant) if one else ("component_variant" not in variant), where
        names = (
            [variant["component_variant"]]
            if "component_variant" in variant
            else variant.get("component_variants", [])
        )
        assert isinstance(names, list) and all(isinstance(name, str) for name in names), where
        for name in names:
            assert components.find(name)[1] is not None, (where, name)


def test_no_manifest_licence_shows_a_review_placeholder():
    for family in Families().families.values():
        for value in family.licence.values():
            assert "[" not in str(value), family.id


def test_the_side_of_the_image_is_called_image_size_never_size_alone():
    for folder in FAMILIES_DIR.iterdir():
        if folder.is_dir() and not folder.name.startswith("_"):
            data = json.loads((folder / MANIFEST_FILE).read_text(encoding="utf-8"))
            label = data.get("params", {}).get("properties", {}).get("resolution", {}).get("x-label")
            if label:
                assert label["en"] != "Size" and label["pt"] != "Tamanho", folder.name
