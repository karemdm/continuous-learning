import json

import numpy as np
import pytest

from continuous_learning.core.storage import write_json
from continuous_learning.core.workspace import Workspace
from continuous_learning.data.media.image_records import ImageRecord
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.labels import Labels
from continuous_learning.labeling.shapes.mask_pixels import mask_name
from continuous_learning.projects import projects as projects_module
from continuous_learning.projects import segmentation_merge
from continuous_learning.projects.project_models import SEGMENTATION
from continuous_learning.projects.projects import Projects
from continuous_learning.projects.segmentation_merge import (
    INSTANCE_SEGMENTATION,
    LOG_FILE,
    SEMANTIC_SEGMENTATION,
    class_map,
    joined_blocks,
    merged_label,
    merged_project,
    needs_merge,
    next_free,
)

AT = "2026-11-20T10:00:00+00:00"
LATER = "2026-11-21T10:00:00+00:00"
IMAGE = "a1b2c3d4e5f60718"
OTHER = "0f1e2d3c4b5a6978"


@pytest.fixture
def workspace(tmp_path):
    with Workspace.open(tmp_path / "ws") as opened:
        yield opened


@pytest.fixture
def projects(workspace):
    return Projects(workspace)


@pytest.fixture
def labels(projects):
    return Labels(projects, Images(projects))


def old_project(types, classes):
    return {
        "format_version": 2,
        "id": "p0001",
        "name": "Cells",
        "description": "",
        "types": types,
        "created": AT,
        "updated": AT,
        "classes": classes,
        "next_class": len(classes) + 1,
    }


def polygon(object_id, class_id):
    points = [[0.1, 0.1], [0.6, 0.1], [0.3, 0.7]]
    return {
        "id": object_id,
        "kind": "polygon",
        "class": class_id,
        "points": points,
        "source": "human",
        "at": AT,
    }


def block(objects, rev=1, at=AT, **extra):
    return {
        "rev": rev,
        "state": "labeled" if objects else "unlabeled",
        "image_classes": [],
        "objects": objects,
        "suggestions": [],
        "rejected_suggestions": [],
        "updated": {"by": "human", "at": at},
        **extra,
    }


def label_file(image_id, blocks):
    return {
        "format_version": 2,
        "image_id": image_id,
        "rev": 0,
        "state": "unlabeled",
        "image_classes": [],
        "objects": [],
        "suggestions": [],
        "rejected_suggestions": [],
        "types": blocks,
    }


def write_old(projects, data, files):
    folder = projects.folder / data["id"]
    write_json(folder / "project.json", data)
    records = {
        image_id: ImageRecord(image_id, f"{image_id}.png", (), ".png", "x", 10, 40, 30, "2026-01-01", "g")
        for image_id in (IMAGE, OTHER)
    }
    write_json(
        folder / "images.json", {"format_version": 1, "images": {k: v.to_json() for k, v in records.items()}}
    )
    for content in files:
        write_json(folder / "labels" / f"{content['image_id']}.json", content)
    return folder


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize("old", [INSTANCE_SEGMENTATION, SEMANTIC_SEGMENTATION])
def test_a_project_of_one_old_type_opens_as_segmentation_with_its_labels(projects, labels, old):
    classes = [{"id": "c001", "name": "A", "color": "#111111"}]
    classes += [{"id": "c002", "name": "Cell", "color": "#222222", "type": old}]
    folder = write_old(
        projects,
        old_project(["classification", old], classes),
        [label_file(IMAGE, {old: block([polygon("o1", "c002")], rev=3, complete=True, absent=["c009"])})],
    )
    (folder / f"labels.{old}.index.json").write_text("{}", encoding="utf-8")
    project = projects.get("p0001")
    assert project.types == ("classification", SEGMENTATION)
    assert [(item.id, item.annotation_type) for item in project.classes] == [
        ("c001", "classification"),
        ("c002", SEGMENTATION),
    ]
    label = labels.get("p0001", IMAGE, annotation_type=SEGMENTATION)
    assert (label.rev, label.complete, label.absent, label.objects[0]["class"]) == (
        3,
        True,
        ("c009",),
        "c002",
    )
    assert not (folder / f"labels.{old}.index.json").exists()
    assert read(folder / "project.json")["types"] == ["classification", SEGMENTATION]
    assert list(read(folder / "labels" / f"{IMAGE}.json")["types"]) == [SEGMENTATION]
    assert "now one type, segmentation" in (folder / LOG_FILE).read_text(encoding="utf-8")
    assert labels.summary("p0001", annotation_type=SEGMENTATION).labeled == 1


def test_a_project_with_both_old_types_joins_the_classes_by_name_and_keeps_every_object(projects, labels):
    pixels = np.zeros((30, 40), dtype=bool)
    pixels[5:15, 5:25] = True
    classes = [
        {"id": "c001", "name": "Cell", "color": "#111111", "type": INSTANCE_SEGMENTATION},
        {"id": "c002", "name": "Dust", "color": "#222222", "type": INSTANCE_SEGMENTATION},
        {"id": "c003", "name": "cell", "color": "#333333", "type": SEMANTIC_SEGMENTATION},
        {"id": "c004", "name": "Stain", "color": "#444444", "type": SEMANTIC_SEGMENTATION},
    ]
    mask = {"id": "o1", "kind": "mask", "class": "c003", "png": f"masks/{IMAGE}/{mask_name('o1', pixels)}"}
    mask |= {"area": 200, "bbox": [5, 5, 20, 10], "source": "human", "at": AT}
    folder = write_old(
        projects,
        old_project([INSTANCE_SEGMENTATION, "detection", SEMANTIC_SEGMENTATION], classes),
        [
            label_file(
                IMAGE,
                {
                    INSTANCE_SEGMENTATION: block([polygon("o1", "c001")], rev=2, complete=True),
                    SEMANTIC_SEGMENTATION: block(
                        [mask, polygon("o2", "c004")], rev=5, at=LATER, complete=True
                    ),
                },
            ),
            label_file(OTHER, {SEMANTIC_SEGMENTATION: block([polygon("o1", "c003")], absent=["c004"])}),
        ],
    )
    project = projects.get("p0001")
    assert project.types == (SEGMENTATION, "detection")
    assert [(item.id, item.name) for item in project.classes_of(SEGMENTATION)] == [
        ("c001", "Cell"),
        ("c002", "Dust"),
        ("c004", "Stain"),
    ]
    both = labels.get("p0001", IMAGE, annotation_type=SEGMENTATION)
    assert [(item["id"], item["class"]) for item in both.objects] == [
        ("o1", "c001"),
        ("o2", "c001"),
        ("o3", "c004"),
    ]
    assert both.objects[1]["png"] == mask["png"]  # the file of the mask is the same
    assert (both.rev, both.complete, both.updated["at"]) == (6, True, LATER)
    one = labels.get("p0001", OTHER, annotation_type=SEGMENTATION)
    assert (one.objects[0]["class"], one.absent) == ("c001", ("c004",))
    log = (folder / LOG_FILE).read_text(encoding="utf-8")
    assert "instance_segmentation, semantic_segmentation" in log
    assert "classes joined by name: cell (c001)" in log
    assert "images with objects of both types kept together: 1" in log
    assert projects.get("p0001").types == (SEGMENTATION, "detection")  # a second read changes nothing
    assert log == (folder / LOG_FILE).read_text(encoding="utf-8")


def test_a_damaged_label_is_left_and_the_others_migrate(projects, labels):
    classes = [{"id": "c001", "name": "Cell", "color": "#111111", "type": INSTANCE_SEGMENTATION}]
    folder = write_old(
        projects,
        old_project([INSTANCE_SEGMENTATION], classes),
        [label_file(IMAGE, {INSTANCE_SEGMENTATION: block([polygon("o1", "c001")])})],
    )
    (folder / "labels" / f"{OTHER}.json").write_text("{", encoding="utf-8")
    (folder / "labels" / "notes.json").write_text("{", encoding="utf-8")
    assert projects.get("p0001").types == (SEGMENTATION,)
    assert labels.get("p0001", IMAGE, annotation_type=SEGMENTATION).objects[0]["class"] == "c001"
    assert (folder / "labels" / f"{OTHER}.json").read_text(encoding="utf-8") == "{"


def test_a_migration_stopped_before_the_project_file_ends_on_the_next_read(projects, monkeypatch):
    classes = [{"id": "c001", "name": "Cell", "color": "#111111", "type": INSTANCE_SEGMENTATION}]
    folder = write_old(
        projects,
        old_project([INSTANCE_SEGMENTATION], classes),
        [label_file(IMAGE, {INSTANCE_SEGMENTATION: block([polygon("o1", "c001")])})],
    )
    monkeypatch.setattr(projects_module, "write_json", stop)
    with pytest.raises(OSError):
        projects.get("p0001")
    assert read(folder / "project.json")["types"] == [INSTANCE_SEGMENTATION]
    assert list(read(folder / "labels" / f"{IMAGE}.json")["types"]) == [SEGMENTATION]
    monkeypatch.undo()
    assert projects.get("p0001").types == (SEGMENTATION,)
    assert read(folder / "labels" / f"{IMAGE}.json")["types"][SEGMENTATION]["objects"][0]["class"] == "c001"


def stop(path, data, **_):
    raise OSError("stopped")


def test_needs_merge_looks_only_at_the_types():
    assert needs_merge({"types": ["classification", SEMANTIC_SEGMENTATION]})
    assert not needs_merge({"types": ["classification", SEGMENTATION]})
    assert not needs_merge({"types": "instance_segmentation"})


def test_the_class_map_keeps_ids_and_joins_by_name_ignoring_case():
    classes = [
        {"id": "c001", "name": "A"},
        {"id": "c002", "name": "Ação", "type": INSTANCE_SEGMENTATION},
        {"id": "c003", "name": "AÇÃO", "type": SEMANTIC_SEGMENTATION},
        {"id": "c004", "name": "Rust", "type": SEMANTIC_SEGMENTATION},
    ]
    assert class_map(classes) == {"c002": "c002", "c003": "c002", "c004": "c004"}
    merged = merged_project(
        old_project(["classification", SEMANTIC_SEGMENTATION, INSTANCE_SEGMENTATION], classes)
    )
    assert merged["types"] == ["classification", SEGMENTATION]
    assert [item["id"] for item in merged["classes"]] == ["c001", "c002", "c004"]


def test_a_label_without_an_old_block_is_not_changed():
    assert merged_label(label_file(IMAGE, {"detection": block([])}), {}) is None
    assert merged_label({"format_version": 1, "image_id": IMAGE}, {}) is None


def test_joined_blocks_keep_what_each_side_said():
    first = block([polygon("o1", "c001")], rev=1, complete=True, absent=["c002", "c003"])
    first["reference"] = {"source": "import", "objects": []}
    second = block([polygon("o1", "c002")], rev=4, at="")
    second.pop("updated")
    second["history"] = [{"class": "c001"}]
    joined = joined_blocks(first, second)
    assert (joined["rev"], joined["state"], "complete" in joined) == (5, "labeled", False)
    assert joined["absent"] == ["c003"]  # c002 has an object now
    assert joined["updated"]["at"] == AT and joined["history"] == [{"class": "c001"}]
    assert joined["reference"] == first["reference"]
    empty = joined_blocks(block([], rev=0), block([], rev=0))
    assert (empty["state"], empty["objects"], "absent" in empty) == ("unlabeled", [], False)


def test_next_free_skips_ids_that_are_not_numbered():
    assert next_free({"o1", "o7", "x", "oz"}) == "o8"
    assert next_free(set()) == "o1"


def test_the_segmentation_id_is_the_same_in_both_modules():
    assert SEGMENTATION == segmentation_merge.SEGMENTATION
