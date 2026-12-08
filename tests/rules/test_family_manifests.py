"""Every in-tree family manifest follows the contract (docs/models/README.md section 2)."""

import json
from collections import Counter

from continuous_learning.ml.families import FAMILIES_DIR, GROUPS, MANIFEST_FILE, Families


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
