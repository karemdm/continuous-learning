"""Every in-tree family manifest follows the contract (docs/models/README.md section 2)."""

from continuous_learning.ml.families import FAMILIES_DIR, MANIFEST_FILE, Families


def test_every_family_folder_has_a_manifest():
    folders = [path for path in FAMILIES_DIR.iterdir() if path.is_dir() and not path.name.startswith("_")]
    assert folders, "no family folder found"
    assert all((folder / MANIFEST_FILE).is_file() for folder in folders)


def test_every_manifest_validates():
    catalogue = Families()
    assert catalogue.damaged == []
    assert "fake-memory" in catalogue.families
