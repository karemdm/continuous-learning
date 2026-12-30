"""Tests of export.results."""

import csv
import json

import pytest

from continuous_learning.core.errors_data import NoResultsToExport
from continuous_learning.core.scheduler import Scheduler
from continuous_learning.core.storage import write_json
from continuous_learning.core.workspace import Workspace
from continuous_learning.data.export.results import (
    ResultOptions,
    anomaly_score,
    csv_text,
    level_word,
    plan_results,
    submit_results,
)
from continuous_learning.data.media.images import Images
from continuous_learning.data.media.tags import Tags
from continuous_learning.labeling.classes.summaries import ClassImport
from continuous_learning.labeling.labels import Labels
from continuous_learning.projects.classes import Classes
from continuous_learning.projects.image_records import ImageRecord
from continuous_learning.projects.projects import Projects

WAIT = 20
IDS = ("a" * 16, "b" * 16, "c" * 16, "d" * 16)


@pytest.fixture
def stack(tmp_path):
    with Workspace.open(tmp_path / "ws") as workspace:
        projects = Projects(workspace)
        project = projects.create("P", types=["classification", "anomaly", "detection"])
        classes = Classes(projects)
        classes.add(project.id, "Cat")
        classes.add(project.id, "Dog")
        classes.add(project.id, "Car", annotation_type="detection")
        records = {
            item: ImageRecord(item, f"{item[0]}.jpg", (), ".jpg", "x", 1, 200, 100, "2026-01-01", "g")
            for item in IDS
        }
        write_json(
            projects.path_of(project.id) / "images.json",
            {"format_version": 1, "images": {key: record.to_json() for key, record in records.items()}},
        )
        images = Images(projects)
        labels = Labels(projects, images)
        scheduler = Scheduler(workspace)
        scheduler.start()
        yield projects.get(project.id), images, labels, scheduler
        scheduler.shutdown()


def class_id(project, name, kind="classification"):
    return next(item.id for item in project.classes_of(kind) if item.name == name)


def guess(class_name_id, level="likely", score=0.9, model=2):
    return {"class": class_name_id, "score": score, "level": level, "model": model, "run": "j1"}


def run(stack, folder, options, tags=None):
    project, images, labels, scheduler = stack
    job = submit_results(scheduler, images, labels, project.id, folder, options, None, tags)
    return scheduler.wait(job.id, WAIT)


def test_level_words_and_anomaly_score(stack):
    project = stack[0]
    assert [level_word(item) for item in ("likely", "uncertain", "dont_know", "x")] == [
        "Likely",
        "Uncertain",
        "Don't know",
        "",
    ]
    classes = {item.id: item for item in project.classes_of("anomaly")}
    normal = next(item.id for item in classes.values() if item.reserved)
    defect = next(item.id for item in classes.values() if not item.reserved)
    assert anomaly_score({"class": normal, "score": 0.8}, classes) == 0.2
    assert anomaly_score({"class": defect, "score": 0.7}, classes) == 0.7


def test_classification_answers_go_to_csv_and_json(stack, tmp_path):
    project, _, labels, _ = stack
    cat, dog = class_id(project, "Cat"), class_id(project, "Dog")
    labels.set_class(project.id, IDS[2], cat, 0)
    labels.suggest_many(project.id, [(IDS[0], guess(cat)), (IDS[1], guess(dog, "uncertain", 0.55))])
    done = run(stack, tmp_path / "out", ResultOptions("classification"))
    assert done.state == "done", done.error_code
    assert done.result["counts"] == {"images": 2, "without_answer": 2}
    with (tmp_path / "out" / "results.csv").open(encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    assert [(row["file"], row["answer"], row["level"], row["score"]) for row in rows] == [
        ("a.jpg", "Cat", "Likely", "0.9"),
        ("b.jpg", "Dog", "Uncertain", "0.55"),
    ]
    assert rows[0]["version"] == "2" and "anomaly_score" not in rows[0]
    document = json.loads((tmp_path / "out" / "results.json").read_text(encoding="utf-8"))
    assert document["type"] == "classification" and document["classes"] == ["Cat", "Dog"]
    assert document["images"][1]["class_id"] == dog


def test_anomaly_adds_the_anomaly_score(stack, tmp_path):
    project, _, labels, _ = stack
    normal = next(item.id for item in project.classes_of("anomaly") if item.reserved)
    labels.suggest_many(project.id, [(IDS[0], guess(normal, score=0.75))], annotation_type="anomaly")
    done = run(stack, tmp_path / "out", ResultOptions("anomaly"))
    assert done.state == "done", done.error_code
    with (tmp_path / "out" / "results.csv").open(encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    assert rows[0]["answer"] == "Normal" and rows[0]["anomaly_score"] == "0.25"


def test_boxes_write_coco_with_a_score(stack, tmp_path):
    project, _, labels, _ = stack
    car = class_id(project, "Car", "detection")
    boxes = [
        {"class": car, "bbox": [0.1, 0.2, 0.5, 0.5], "score": 0.8, "level": "likely"},
        {"class": car, "bbox": [0.0, 0.0, 0.1, 0.1], "score": 0.3, "level": "uncertain"},
    ]
    labels.suggest_boxes_many(project.id, [(IDS[3], {"boxes": boxes, "model": 1, "run": "j1"})])
    done = run(stack, tmp_path / "out", ResultOptions("detection"))
    assert done.state == "done", done.error_code
    with (tmp_path / "out" / "results.csv").open(encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    assert rows == [
        {"image_id": IDS[3], "file": "d.jpg", "objects": "2", "likely": "1", "uncertain": "1", "version": "1"}
    ]
    coco = json.loads((tmp_path / "out" / "results_coco.json").read_text(encoding="utf-8"))
    assert coco["categories"] == [{"id": 1, "name": "Car"}]
    first = next(item for item in coco["annotations"] if item["score"] == 0.8)
    assert first["bbox"] == [20.0, 20.0, 100.0, 50.0] and first["category_id"] == 1


def test_a_tag_and_a_selection_narrow_the_images(stack, tmp_path):
    project, images, labels, _ = stack
    cat = class_id(project, "Cat")
    labels.suggest_many(project.id, [(item, guess(cat)) for item in IDS])
    tags = Tags(images.projects)
    tags.add(project.id, [IDS[1], IDS[2]], "night")
    tagged = run(stack, tmp_path / "tag", ResultOptions("classification", tag="night"), tags)
    assert tagged.result["counts"]["images"] == 2
    picked = run(stack, tmp_path / "pick", ResultOptions("classification", "selected", (IDS[3],)), tags)
    assert picked.result["counts"]["images"] == 1


def test_an_image_kept_to_measure_never_gives_its_answer(stack, tmp_path):
    project, _, labels, _ = stack
    cat = class_id(project, "Cat")
    references = [ClassImport(IDS[0], cat), ClassImport(IDS[3], cat)]
    labels.import_references(project.id, references, "measure_some")
    labels.suggest_many(project.id, [(IDS[0], guess(cat)), (IDS[1], guess(cat))])
    done = run(stack, tmp_path / "out", ResultOptions("classification"))
    # both images kept to measure are counted as such, the one without an answer too
    assert done.result["counts"] == {"images": 1, "without_answer": 1, "kept_to_measure_left_out": 2}
    assert IDS[0] not in (tmp_path / "out" / "results.csv").read_text(encoding="utf-8-sig")


def test_nothing_answered_is_refused(stack):
    project, images, labels, _ = stack
    with pytest.raises(NoResultsToExport):
        plan_results(images, labels, project.id, ResultOptions("classification"))


def test_a_folder_that_got_files_is_left_alone(stack, tmp_path):
    project, _, labels, _ = stack
    labels.suggest_many(project.id, [(IDS[0], guess(class_id(project, "Cat")))])
    out = tmp_path / "out"
    out.mkdir()
    (out / "mine.txt").write_text("keep", encoding="utf-8")
    done = run(stack, out, ResultOptions("classification"))
    assert done.state == "failed" and done.error_code == "export_folder_not_empty"
    assert [path.name for path in out.iterdir()] == ["mine.txt"]


def test_csv_text_has_a_bom_and_empty_cells():
    text = csv_text([{"image_id": "x", "file": "x.jpg", "answer": "", "level": "", "score": 0.0}], False)
    assert text.startswith("﻿image_id,file,answer,level,score,version\n")
    assert text.endswith("x,x.jpg,,,0.0,\n")


def test_csv_text_marks_a_file_name_and_an_answer_that_start_as_a_formula():
    row = {"image_id": "x", "file": "+x.jpg", "answer": "=1+1", "level": "", "score": -0.5}
    assert csv_text([row], False).endswith("x,'+x.jpg,'=1+1,,-0.5,\n")
