import json

import pytest

from continuous_learning.core.errors_data import NoResultsToExport
from continuous_learning.data.export.dataset_export import RESUME_DATASET, submit_export
from continuous_learning.data.export.plan import ExportOptions, export_args
from continuous_learning.data.export.remakes import resume_dataset, resume_results, resume_training
from continuous_learning.data.export.results import ResultOptions
from continuous_learning.data.export.split import SplitOptions
from continuous_learning.data.export.training_set import RESUME_TRAINING, submit_training_export
from continuous_learning.projects.project_models import CLASSIFICATION
from continuous_learning.projects.tasks import Tasks

WAIT = 30


def stored_resume(scheduler, job_id):
    jobs = json.loads((scheduler.workspace.root / "queue.json").read_text(encoding="utf-8"))["jobs"]
    return next(job["resume"] for job in jobs if job["id"] == job_id)


def test_an_export_still_waiting_is_queued_again_with_its_folder_and_options(stack, source, tmp_path):
    projects, images, labels, _, scheduler = stack
    chosen = ExportOptions(scope="selected", ids=tuple(sorted(images.load(source))[:2]), layout="csv")
    with scheduler.hold():
        job = submit_export(scheduler, images, labels, source, tmp_path / "out", chosen)
        resume = json.loads(json.dumps(stored_resume(scheduler, job.id)))  # as queue.json reads it back
        assert resume["name"] == RESUME_DATASET and resume["midway"] is False
        scheduler.cancel(job.id)
        again = resume_dataset(scheduler, images, labels, Tasks(projects, images), **resume["args"])
    assert again.params == job.params
    assert scheduler.wait(again.id, WAIT).result["counts"]["images"] == 2


def test_a_training_set_still_waiting_is_queued_again_with_its_split(stack, source, tmp_path):
    _, images, labels, _, scheduler = stack
    split = SplitOptions(shares=(50, 25, 25), seed=3)
    with scheduler.hold():
        job = submit_training_export(
            scheduler, images, labels, source, tmp_path / "out", CLASSIFICATION, split
        )
        resume = json.loads(json.dumps(stored_resume(scheduler, job.id)))
        assert resume["name"] == RESUME_TRAINING and resume["midway"] is False
        scheduler.cancel(job.id)
        again = resume_training(scheduler, images, labels, **resume["args"])
    assert again.params == job.params and again.params["shares"] == "50/25/25"
    assert scheduler.wait(again.id, WAIT).state == "done"


def test_an_export_of_answers_is_asked_again_with_its_options(stack, source, tmp_path):
    projects, images, labels, _, scheduler = stack
    asked = json.loads(json.dumps(export_args(source, tmp_path / "out", ResultOptions(CLASSIFICATION))))
    with pytest.raises(NoResultsToExport):  # the options were read back and the export planned again
        resume_results(scheduler, images, labels, Tasks(projects, images), **asked)
