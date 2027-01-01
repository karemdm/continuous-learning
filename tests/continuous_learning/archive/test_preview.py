from continuous_learning.archive.preview import (
    archive_stem,
    family_name,
    free_target,
    videos_preview,
    weights_preview,
)
from continuous_learning.ml.catalog.families import Families


def test_the_weights_of_each_version_are_listed_with_their_licences(kit):
    preview = weights_preview(kit.project_dir)
    (entry,) = preview["versions"]
    assert entry["version"] == 1 and entry["files"] == ["head.npz"] and entry["licences"]
    assert entry["name"]["en"]  # the name of the family, as the catalogue gives it


def test_a_project_without_versions_has_no_weights(tmp_path):
    (tmp_path / "project.json").write_text("{}", encoding="utf-8")
    assert weights_preview(tmp_path) == {"versions": []}


def test_the_videos_an_export_would_add_are_counted_with_their_size(tmp_path):
    assert videos_preview(tmp_path) == {"count": 0, "bytes": 0}
    folder = tmp_path / "videos"
    folder.mkdir()
    (folder / "0123456789abcdef.mp4").write_bytes(b"x" * 10)
    (folder / "0123456789abcdef.json").write_text("{}", encoding="utf-8")
    (folder / "fedcba9876543210.avi").write_bytes(b"x" * 5)
    assert videos_preview(tmp_path) == {"count": 2, "bytes": 15}


def test_the_file_is_named_after_the_project_without_unsafe_characters():
    assert archive_stem("Flowers") == "Flowers"
    assert archive_stem('a/b:c*"d') == "a b c d"
    assert archive_stem("  ..  ") == "project"
    assert len(archive_stem("x" * 200)) == 80
    assert archive_stem("CON") == "_CON" and archive_stem("nul.") == "_nul"


def test_a_free_name_is_chosen_so_nothing_is_overwritten(tmp_path):
    assert free_target(tmp_path, "Flowers") == tmp_path / "Flowers.zip"
    (tmp_path / "Flowers.zip").write_bytes(b"x")
    (tmp_path / "Flowers (2).zip").write_bytes(b"x")
    assert free_target(tmp_path, "Flowers") == tmp_path / "Flowers (3).zip"


def test_a_family_the_catalogue_lacks_has_no_name():
    assert family_name("no-such-family", Families()) == {}
