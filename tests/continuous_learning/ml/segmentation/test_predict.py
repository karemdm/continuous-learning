"""Tests of segmentation.predict."""

import pytest
from tests.continuous_learning.ml.segmentation.conftest import SEGMENTATION, WAIT

from continuous_learning.core.errors_ml import ModelNotPredictable
from continuous_learning.ml.segmentation import predict as segment_predict
from continuous_learning.ml.versions.versions import write_current


def stop_after_the_hook(_python, _root, _spec, _context, _limits, after):
    """A ``run_operation`` of a job cancelled while the worker ran: the hook runs, there is no run folder."""
    after()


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


def test_a_prediction_cancelled_while_the_worker_runs_reports_it_and_brings_the_cache_under_its_ceiling(
    kit, monkeypatch, tmp_path
):
    kit.populate(teach=6, unlabelled=2)
    kit.scheduler.wait(kit.train().id, WAIT)
    write_current(kit.project_dir, SEGMENTATION, 1)
    trimmed = []
    monkeypatch.setattr(segment_predict, "run_operation", stop_after_the_hook)
    monkeypatch.setattr(segment_predict, "patch_cache_folder", lambda *_: tmp_path / "cache")
    monkeypatch.setattr(segment_predict, "enforce_ceiling", lambda *args: trimmed.append(args))
    done = kit.scheduler.wait(kit.predict().id, WAIT)
    assert done.result == {"cancelled": True, "model": 1} and len(trimmed) == 1


def test_a_version_of_another_family_cannot_be_predicted_with_this_module(kit):
    kit.populate(teach=4, unlabelled=1)
    kit.scheduler.wait(kit.train().id, WAIT)
    write_current(kit.project_dir, SEGMENTATION, 1)
    card_path = kit.project_dir / "models" / "m1" / "card.json"
    text = card_path.read_text(encoding="utf-8").replace('"fake-instance"', '"fake-detect"')
    card_path.write_text(text, encoding="utf-8")
    with pytest.raises(ModelNotPredictable):
        kit.predict()
