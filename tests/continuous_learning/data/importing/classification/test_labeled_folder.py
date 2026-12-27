from pathlib import Path

import pytest

from continuous_learning.data.importing.classification.labeled_folder import (
    FILE,
    ROOT,
    Level,
    class_name,
    describe_levels,
    scan_folder,
    suggest,
)
from continuous_learning.data.media.image_collect import check_folder


def test_class_name_counts_from_the_root_or_from_the_file():
    parts = ("MT_Crack", "Imgs")
    assert class_name(parts, ROOT, 1) == "MT_Crack" and class_name(parts, ROOT, 2) == "Imgs"
    assert class_name(parts, FILE, 1) == "Imgs" and class_name(parts, FILE, 2) == "MT_Crack"
    assert class_name(parts, FILE, 3) is None and class_name(parts, ROOT, 3) is None
    assert class_name((), ROOT, 1) is None and class_name(parts, ROOT, 0) is None


def test_describe_levels_tells_names_and_an_example_for_each_level():
    folders = [("A", "Imgs"), ("B", "Imgs"), ("B", "x", "Imgs")]
    levels = {(item.anchor, item.level): item for item in describe_levels(folders)}
    assert levels[(ROOT, 1)] == Level(ROOT, 1, 2, "A")
    assert levels[(ROOT, 2)] == Level(ROOT, 2, 2, "Imgs")
    assert levels[(FILE, 1)].example == "Imgs" and levels[(FILE, 1)].names == 1
    assert levels[(FILE, 2)].names == 3
    assert (ROOT, 4) not in levels


def test_levels_that_give_every_folder_the_same_class_are_offered_once():
    # one level of class folders: "right under the chosen folder" and "the parent of the image" are the same
    levels = describe_levels([("daisy",), ("rose",)])
    assert [(item.anchor, item.level) for item in levels] == [(ROOT, 1)]
    # an export: images/<class> and reference/<class>, two pairs of equal levels
    export = describe_levels([("images", "A"), ("images", "B"), ("reference", "A")])
    assert [(item.anchor, item.level) for item in export] == [(ROOT, 1), (ROOT, 2)]


def test_suggest_prefers_the_folder_under_the_root_then_the_parent_then_higher():
    assert suggest(describe_levels([("A",), ("B",)])) == Level(ROOT, 1, 2, "A")
    assert suggest(describe_levels([("train", "A"), ("train", "B")])) == Level(ROOT, 2, 2, "A")
    assert suggest(describe_levels([("train", "A"), ("val", "x", "B")])) == Level(FILE, 1, 2, "A")
    assert suggest(describe_levels([("Train", "A"), ("test", "B")])) == Level(ROOT, 2, 2, "A")
    only_one = describe_levels([("A",)])
    assert suggest(only_one) == only_one[0]
    assert suggest([]) == Level(ROOT, 1, 0, "")


def test_the_grandparent_is_the_class_of_an_imgs_dataset(tmp_path, dataset):
    root = dataset.build(tmp_path / "mt", {"MT_Crack": 2, "MT_Free": 3}, inner=("Imgs",), masks=True)
    (root / "README.md").write_text("x", encoding="utf-8")
    found = scan_folder(check_folder(str(root)), FILE, 2)
    assert (found.anchor, found.level) == (FILE, 2) and found.scan.ignored == 1
    assert sorted(set(found.scan.keys), key=str) == ["MT_Crack", "MT_Free"]
    assert len(found.scan.candidates) == 10  # photos and masks
    assert found.suggested == Level(ROOT, 1, 2, "MT_Crack")


def test_without_a_level_the_suggested_one_is_used(tmp_path, dataset):
    root = dataset.build(tmp_path / "ds", {"cats": 2, "dogs": 1})
    found = scan_folder(check_folder(str(root)))
    assert (found.anchor, found.level) == (ROOT, 1) and set(found.scan.keys) == {"cats", "dogs"}


def test_files_too_near_the_root_have_no_class(tmp_path, dataset, make_image):
    root = dataset.build(tmp_path / "ds", {"cats": 1, "dogs": 1})
    make_image(root / "loose.jpg", seed=1)
    found = scan_folder(Path(check_folder(str(root))), ROOT, 1)
    by_file = {item.name: key for item, key in zip(found.scan.candidates, found.scan.keys, strict=True)}
    assert by_file["loose.jpg"] is None and by_file["0.jpg"] in {"cats", "dogs"}


@pytest.mark.parametrize("anchor, level", [("sideways", 1), (ROOT, 0), (ROOT, None)])
def test_a_wrong_level_is_a_programming_error(tmp_path, anchor, level):
    with pytest.raises(ValueError):
        scan_folder(tmp_path, anchor, level)
