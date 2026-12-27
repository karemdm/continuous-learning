"""Tests of segmentation.predict."""

from tests.continuous_learning.ml.segmentation.conftest import SEGMENTATION, WAIT

from continuous_learning.ml.segmentation import predict as segment_predict
from continuous_learning.ml.versions.versions import write_current


def test_a_prediction_after_another_version_became_current_writes_nothing(kit, monkeypatch):
    kit.populate(teach=6, unlabelled=2)
    kit.scheduler.wait(kit.train().id, WAIT)
    write_current(kit.project_dir, SEGMENTATION, 1)
    monkeypatch.setattr(segment_predict, "writes_suggestions", lambda *_: False)
    done = kit.scheduler.wait(kit.predict().id, WAIT)
    assert done.result["suggested"] == 0 and done.result["current"] is False


def test_two_predictions_asked_at_once_queue_one_job_that_both_follow(kit, at_once):
    kit.populate(teach=6, unlabelled=2)
    kit.scheduler.wait(kit.train().id, WAIT)
    write_current(kit.project_dir, SEGMENTATION, 1)
    with kit.scheduler.hold():
        jobs = at_once(kit.scheduler, kit.predict)
    assert len(jobs) == 2 and jobs[0].id == jobs[1].id
    assert [job.kind for job in kit.scheduler.list(kit.pid)].count(segment_predict.PREDICT) == 1
    kit.scheduler.wait(jobs[0].id, WAIT)
