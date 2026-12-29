"""Tests of ml.core.kept_phase."""

import json

from continuous_learning.ml.core.kept_phase import (
    STAMPED,
    LastProgress,
    answer_stamp,
    keep,
    kept,
    kept_path,
    report_kept,
)
from continuous_learning.ml.core.protocol import Message
from continuous_learning.ml.workers import _common


def fit_spec(**inputs):
    return {"op": "fit", "family": "fake-detect", "params": {}, "inputs": inputs, "out_dir": "out"}


class Context:
    def __init__(self):
        self.seen = []

    def progress(self, done, total, unit="items", phase=None, kept=0):
        self.seen.append((done, total, unit, phase, kept))


def test_only_a_fit_is_kept_in_the_output_folder_of_its_run(tmp_path):
    assert kept_path(tmp_path, fit_spec()) == tmp_path / "out" / "phases" / "fit.json"
    assert kept_path(tmp_path, {**fit_spec(), "op": "predict"}) is None


def test_an_answer_is_given_back_only_for_the_same_inputs(tmp_path):
    spec = fit_spec(classes=["a"], predict=[{"id": "i1"}])
    path = kept_path(tmp_path, spec)
    assert kept(path, spec) is None  # nothing kept yet
    keep(path, spec, {"trained": True}, {"phase": "predict", "total": 3, "unit": None})
    assert kept(path, spec) == {
        "result": {"trained": True},
        "progress": {"phase": "predict", "total": 3, "unit": None},
    }
    assert kept(path, fit_spec(classes=["a"], predict=[{"id": "i2"}])) is None  # another image to answer
    assert kept(path, {**spec, "params": {"seed": 1}}) is None
    assert answer_stamp(spec) == json.loads(path.read_text(encoding="utf-8"))["stamp"]


def test_a_damaged_answer_is_not_kept(tmp_path):
    spec = fit_spec()
    path = kept_path(tmp_path, spec)
    path.parent.mkdir(parents=True)
    path.write_text('{"stamp": ', encoding="utf-8")
    assert kept(path, spec) is None
    path.write_text(json.dumps({"stamp": answer_stamp(spec), "result": []}), encoding="utf-8")
    assert kept(path, spec) is None


def test_the_last_progress_is_remembered_and_every_line_passed_on():
    passed = []
    watch = LastProgress(passed.append)
    first = Message("progress", "j0001", "t", {"phase": "train", "done": 1, "total": 5})
    other = Message("log", "j0001", "t", {"message": "hi"})
    watch(first)
    watch(other)
    assert watch.last == {"phase": "train", "total": 5, "unit": None} and passed == [first, other]


def test_a_kept_phase_is_reported_done_and_kept_whole():
    context = Context()
    report_kept(context, {"phase": "predict", "total": 4, "unit": "images"})
    report_kept(context, {})  # no progress before: nothing to say
    assert context.seen == [(4, 4, "images", "predict", 4)]


def test_the_answer_is_stamped_with_the_same_settings_as_the_lines_of_the_workers():
    assert STAMPED == _common.STAMPED  # the app keeps its own copy: the workers module needs NumPy


def test_the_answer_and_the_lines_of_the_workers_share_one_stamp_rule(tmp_path):
    dataset = tmp_path / "dataset.jsonl"
    dataset.write_text('{"image_id": "a"}\n', encoding="utf-8")
    spec = {"op": "fit", "family": "f", "seed": 3, "params": {"k": 1}, "inputs": {"dataset": str(dataset)}}
    assert answer_stamp(spec) == _common.inputs_stamp(spec)
    asked = {**spec, "inputs": {**spec["inputs"], "predict": [{"id": "b"}]}}
    assert answer_stamp(asked) != _common.inputs_stamp(asked) == _common.inputs_stamp(spec)  # lists only
