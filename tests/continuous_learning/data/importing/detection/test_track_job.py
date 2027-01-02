"""Tests of data.importing.detection.track_job."""

import pytest
from tests.continuous_learning.data.importing.detection.conftest import DETECTION, VIDEO, WAIT, write_mot

from continuous_learning.core.errors_projects import ClassNotFound
from continuous_learning.data.importing.classification.labeled_names import EXISTING, NEW
from continuous_learning.data.importing.classification.labeled_plan import ClassChoice
from continuous_learning.data.importing.detection.track_job import (
    IMPORT_TRACKS,
    resume_import_tracks,
    submit_import_tracks,
)


def test_the_apply_is_a_job_that_can_be_made_again_without_new_classes(stack, tmp_path, clip):
    projects, images, labels, classes, scheduler = stack
    project_id, frames = clip
    path = str(write_mot(tmp_path / "seq"))
    choices = [ClassChoice("car", EXISTING, "c001"), ClassChoice("bus", NEW, None)]
    job = submit_import_tracks(scheduler, images, labels, classes, project_id, path, choices)
    assert (job.kind, job.params["video"], job.params["frames"], job.params["format"]) == (
        IMPORT_TRACKS,
        VIDEO,
        3,
        "mot",
    )
    done = scheduler.wait(job.id, WAIT)
    assert done.state == "done", done.error
    assert done.result["video"]["frames"] == 4 and done.result["classes_created"] == ["bus"]
    assert done.result["frames"] == {"set": 0, "replaced": 3, "same": 0} and done.result["cancelled"] is False
    asked = {"project_id": project_id, "path": path, "annotation_type": DETECTION, "complete": True}
    made = resume_import_tracks(
        scheduler, images, labels, **asked, by_name={"car": "c001", "bus": "c002"}, created=["bus"]
    )
    again = scheduler.wait(made.id, WAIT)
    assert again.result["frames"] == {"set": 0, "replaced": 0, "same": 3}
    assert [item.name for item in projects.get(project_id).classes_of(DETECTION)] == ["car", "bus"]
    assert labels.get(project_id, frames[2], annotation_type=DETECTION).objects[0]["class"] == "c002"


def test_a_resume_is_refused_when_a_class_was_deleted(stack, tmp_path, clip):
    _, images, labels, _, scheduler = stack
    project_id, _ = clip
    path = str(write_mot(tmp_path / "seq"))
    with pytest.raises(ClassNotFound):
        resume_import_tracks(
            scheduler,
            images,
            labels,
            project_id=project_id,
            path=path,
            annotation_type=DETECTION,
            by_name={"car": "c009", "bus": None},
            created=[],
            complete=True,
        )
