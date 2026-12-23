import json

import pytest

from continuous_learning.core.errors_install import (
    ExampleNotFound,
)
from continuous_learning.data.examples import (
    EXAMPLES_DIR,
    ExampleError,
    Examples,
    validate_example,
)


def test_the_catalogue_entry_of_the_package_is_valid_and_pins_what_it_downloads():
    examples = Examples()
    assert not examples.damaged
    example = examples.get("concrete-surface")
    assert example.licence == "CC BY 4.0" and example.type == "classification"
    assert example.url.startswith("https://") and len(example.sha256) == 64 and example.bytes > 0
    assert (
        sorted(example.classes) == ["cracked", "healthy"]
        and example.images == 132
        and example.teach_per_class == 10
        and (len(example.labeled), len(example.unlabeled)) == (60, 72)
    )
    assert not set(example.labeled) & set(example.unlabeled)
    assert example.folders == ["_unlabeled", "cracked", "healthy"]
    assert sorted(path.name for path in EXAMPLES_DIR.glob("*.json")) == [
        "concrete-surface.json",
        "fridge-objects.json",
    ]


def test_the_detection_entry_of_the_package_pins_labelled_and_unlabelled_images_by_file_name():
    example = Examples().get("fridge-objects")
    assert example.type == "detection" and example.licence == "MIT (repository)" and example.images == 125
    assert sorted(example.classes) == ["can", "carton", "milk_bottle", "water_bottle"]
    assert (len(example.labeled), len(example.unlabeled), example.teach_per_class) == (40, 85, 10)
    assert not set(example.labeled) & set(example.unlabeled)
    assert {"127.jpg", "33.jpg", "34.jpg"}.isdisjoint({*example.labeled, *example.unlabeled})  # near-copies
    assert example.folders == ["_unlabeled", "annotations", "images"]


@pytest.mark.parametrize(
    ("change", "field"),
    [
        ({"type": "anomaly"}, "type"),
        ({"images_folder": ""}, "images_folder"),
        ({"annotations_folder": "a/b"}, "annotations_folder"),
        ({"annotations_folder": "images"}, "annotations_folder"),
        ({"images_folder": "_unlabeled"}, "images_folder"),
        ({"labeled": ["cat/img_0.jpg"], "images": 1}, "labeled"),
    ],
)
def test_a_detection_entry_names_two_plain_folders_and_pins_file_names(example_kit, change, field):
    example_kit.build_boxes()
    path = example_kit.folder / "tiles.json"
    data = {**json.loads(path.read_text(encoding="utf-8")), **change}
    with pytest.raises(ExampleError) as raised:
        validate_example(data, path)
    assert raised.value.field == field


def test_a_detection_entry_may_have_a_single_class(example_kit):
    example_kit.build_boxes()
    path = example_kit.folder / "tiles.json"
    data = {**json.loads(path.read_text(encoding="utf-8")), "classes": ["tile"]}
    assert validate_example(data, path).classes == ("tile",)
    with pytest.raises(ExampleError) as raised:
        validate_example({**data, "classes": []}, path)
    assert raised.value.field == "classes"


def test_an_example_that_is_not_in_the_catalogue_is_not_found(example_kit):
    with pytest.raises(ExampleNotFound):
        example_kit.build().get("other")


def test_a_damaged_entry_is_set_aside_with_its_reason(example_kit):
    example_kit.build()
    (example_kit.folder / "broken.json").write_text("{not json", encoding="utf-8")
    (example_kit.folder / "short.json").write_text(json.dumps({"id": "short"}), encoding="utf-8")
    examples = Examples((example_kit.folder,))
    assert set(examples.examples) == {"tiles"} and set(examples.damaged) == {"broken", "short"}


@pytest.mark.parametrize(
    ("change", "field"),
    [
        ({"sha256": "abc"}, "sha256"),
        ({"bytes": 0}, "bytes"),
        ({"bytes": True}, "bytes"),
        ({"classes": ["only"]}, "classes"),
        ({"url": "http://example.org/a.zip"}, "url"),
        ({"file": "../a.zip"}, "file"),
        ({"folder": "../up"}, "folder"),
        ({"folder": "/abs"}, "folder"),
        ({"name": {"en": "x"}}, "name"),
        ({"id": "other"}, "id"),
        ({"author": " "}, "author"),
    ],
)
def test_an_entry_that_breaks_the_contract_names_the_field(example_kit, change, field):
    example_kit.build()
    path = example_kit.folder / "tiles.json"
    data = {**json.loads(path.read_text(encoding="utf-8")), **change}
    with pytest.raises(ExampleError) as raised:
        validate_example(data, path)
    assert raised.value.field == field


def test_an_entry_must_be_an_object(tmp_path):
    with pytest.raises(ExampleError):
        validate_example([], tmp_path / "x.json")


def test_without_pinned_images_every_labelled_image_teaches(example_kit, tmp_path):
    entry = json.loads(next(example_kit.build().roots[0].glob("*.json")).read_text(encoding="utf-8"))
    path = tmp_path / "tiles.json"
    assert validate_example(entry, path).teach_per_class is None
    assert validate_example({**entry, "teach": 2}, path).teach_per_class == 2
    for bad in (-1, True, "4"):
        with pytest.raises(ExampleError):
            validate_example({**entry, "teach": bad}, path)


@pytest.mark.parametrize(
    "change",
    [
        {"labeled": "cracked/a.jpg"},
        {"labeled": ["other/a.jpg"], "images": 1},
        {"labeled": ["cracked/a.jpg", "cracked/a.jpg"], "images": 2},
        {"unlabeled": ["cracked/.hidden"], "images": 1},
        {"unlabeled": ["cracked/x/a.jpg"], "images": 1},
        {"labeled": ["cracked/cracked_0.jpg"], "images": 5},
    ],
)
def test_pinned_images_must_be_distinct_files_of_a_class_folder_counted_in_images(
    example_kit, tmp_path, change
):
    entry = json.loads(next(example_kit.build().roots[0].glob("*.json")).read_text(encoding="utf-8"))
    with pytest.raises(ExampleError):
        validate_example({**entry, **change}, tmp_path / "tiles.json")
