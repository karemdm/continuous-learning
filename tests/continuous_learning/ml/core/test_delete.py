from types import SimpleNamespace

import pytest

from continuous_learning.core.errors_ml import ModelIsCurrent
from continuous_learning.core.storage import write_json
from continuous_learning.core.workspace import Workspace
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.classes.summaries import ClassImport
from continuous_learning.labeling.labels import Labels
from continuous_learning.ml.core.delete import (
    USING_KINDS,
    busy_reason,
    delete_version,
    version_impact,
)
from continuous_learning.ml.versions.models import (
    next_number,
    numbers,
    reserve_number,
    retire_number,
    retired_highest,
    write_card,
)
from continuous_learning.ml.versions.versions import suggesting_version, write_current
from continuous_learning.projects.classes import Classes
from continuous_learning.projects.image_records import ImageRecord
from continuous_learning.projects.projects import Projects


def job(kind, state, model, annotation_type="classification"):
    return SimpleNamespace(kind=kind, state=state, params={"type": annotation_type, "model": model})


def scheduler(*jobs):
    return SimpleNamespace(list=lambda project: list(jobs))


def test_a_retired_number_is_never_given_again(tmp_path):
    assert retired_highest(tmp_path) == 0
    assert [reserve_number(tmp_path) for _ in range(3)] == [1, 2, 3]
    retire_number(tmp_path, 3)
    (tmp_path / "models" / "m3").rmdir()
    assert numbers(tmp_path) == [1, 2] and next_number(tmp_path) == 4
    retire_number(tmp_path, 1)  # a smaller number never lowers the highest
    assert retired_highest(tmp_path) == 3 and reserve_number(tmp_path) == 4


def test_a_damaged_retired_file_counts_as_nothing_retired(tmp_path):
    reserve_number(tmp_path)
    (tmp_path / "models" / "retired.json").write_text("not json")
    assert retired_highest(tmp_path) == 0 and next_number(tmp_path) == 2


def test_only_active_jobs_on_that_version_and_type_keep_it(tmp_path):
    queue = scheduler(
        job("ml_predict", "running", 2),
        job("ml_export_model", "queued", 2),
        job("ml_apply_model", "done", 2),  # ended
        job("ml_predict", "running", 3),  # another version
        job("ml_predict", "running", 2, "detection"),  # another type
        job("ml_train", "running", 2),  # a training uses no existing version
    )
    assert busy_reason(queue, "p1", "classification", 2) == "ml_export_model, ml_predict"
    assert busy_reason(queue, "p1", "classification", 4) is None
    assert USING_KINDS == {"ml_predict", "ml_measure", "ml_export_model", "ml_apply_model"}


@pytest.fixture
def store(tmp_path):
    """Labels of a classification project with two classes, four images and the versions m1 and m2."""
    with Workspace.open(tmp_path / "ws") as opened:
        projects = Projects(opened)
        pid = projects.create("P").id
        for name in ("A", "B"):
            Classes(projects).add(pid, name)
        ids = [f"{n:016x}" for n in range(1, 5)]
        records = {
            key: ImageRecord(key, f"{key}.jpg", (), ".jpg", "x", 10, 4, 3, "2026-01-01", "g") for key in ids
        }
        data = {"format_version": 1, "images": {key: item.to_json() for key, item in records.items()}}
        write_json(projects.path_of(pid) / "images.json", data)
        for number in (1, 2):
            write_card(projects.path_of(pid), number, {"type": "classification"})
        yield Labels(projects, Images(projects)), pid, ids


def guess(class_id, model):
    return {"class": class_id, "score": 0.9, "level": "likely", "model": model, "run": f"j{model}"}


def test_deleting_the_suggesting_version_removes_its_suggestions_and_never_a_label(store):
    labels, pid, ids = store
    labels.set_class(pid, ids[3], "c001", 0)
    labels.suggest_many(
        pid, [(ids[0], guess("c001", 1)), (ids[1], guess("c002", 2)), (ids[2], guess("c001", 2))]
    )
    queue = scheduler()
    assert version_impact(queue, labels, pid, "classification", 2)["suggestions"] == 2
    assert version_impact(queue, labels, pid, "classification", 1)["suggestions"] == 1
    assert delete_version(queue, labels, pid, "classification", 2)["suggestions"] == 2
    assert [labels.get(pid, image).suggestions for image in ids[1:3]] == [(), ()]
    assert labels.get(pid, ids[0]).suggestions[0]["model"] == 1  # another version keeps its suggestion
    assert labels.get(pid, ids[3]).class_label.class_id == "c001"
    assert suggesting_version(labels.projects.path_of(pid), "classification") is None


def test_the_images_kept_to_measure_are_not_counted_among_the_suggestions_it_removes(store):
    labels, pid, ids = store
    labels.import_references(pid, [ClassImport(ids[0], "c001")], "measure_some")
    labels.suggest_many(pid, [(ids[0], guess("c001", 2)), (ids[1], guess("c002", 2))])
    assert version_impact(scheduler(), labels, pid, "classification", 2)["suggestions"] == 1
    assert delete_version(scheduler(), labels, pid, "classification", 2)["suggestions"] == 2  # both go


def test_deleting_a_version_whose_suggestions_were_replaced_changes_nothing_on_the_images(store):
    labels, pid, ids = store
    labels.suggest_many(pid, [(ids[0], guess("c001", 2))])
    write_current(labels.projects.path_of(pid), "classification", 2)
    with pytest.raises(ModelIsCurrent):
        delete_version(scheduler(), labels, pid, "classification", 2)
    before = labels.path_of(pid, ids[0]).read_bytes()
    assert delete_version(scheduler(), labels, pid, "classification", 1)["suggestions"] == 0
    assert labels.path_of(pid, ids[0]).read_bytes() == before
    assert suggesting_version(labels.projects.path_of(pid), "classification") == 2
