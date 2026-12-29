import json

import numpy as np
from tests.continuous_learning.ml.workers.conftest import load_worker

kept_scores = load_worker("_kept_scores")


class Session:
    def __init__(self, stop_after=None):
        self.steps = []
        self.stop_after = stop_after

    def progress(self, phase, done, total, kept=0):
        self.steps.append((phase, done, total, kept))

    def cancelled(self):
        return self.stop_after is not None and len(self.steps) > self.stop_after


def answer(asked, batch):
    asked.extend(image["id"] for image in batch)
    return [
        (image["id"], np.full((2, 2), index, np.float32), float(index), np.ones(3, np.float32))
        for index, image in enumerate(batch)
        if image["id"] != "bad"
    ]


def score(tmp_path, session, stamp="s1", ids=("a", "b", "c", "bad")):
    asked = []
    images = [{"id": image_id} for image_id in ids]
    result = kept_scores.score_kept(
        session, tmp_path, images, stamp, 2, 3, lambda batch: answer(asked, batch)
    )
    return result, asked


def test_every_answer_is_kept_and_written_in_the_order_of_the_spec(tmp_path):
    result, asked = score(tmp_path, Session())
    assert asked == ["a", "b", "c", "bad"] and result["scored"] == 3 and result["skipped"] == ["bad"]
    assert json.loads((tmp_path / "ids.json").read_text()) == ["a", "b", "c"]
    assert np.load(tmp_path / "image_scores.npy").tolist() == [0.0, 1.0, 0.0]
    assert np.load(tmp_path / "vectors.npy").shape == (3, 3)
    assert np.load(tmp_path / "anomaly" / "b.npy").dtype == np.float16


def test_a_job_that_resumes_answers_only_the_images_left(tmp_path):
    result, _ = score(tmp_path, Session(stop_after=1))  # stopped after the first batch
    assert result["scored"] == 2
    session = Session()
    result, asked = score(tmp_path, session)
    assert asked == ["c", "bad"] and session.steps[0] == ("score", 2, 4, 2) and result["scored"] == 3
    _, asked = score(tmp_path, Session(), stamp="s2")  # another bank or settings: nothing kept
    assert asked == ["a", "b", "c", "bad"]


def test_no_image_gives_empty_results_of_the_width(tmp_path):
    result, _ = score(tmp_path, Session(), ids=())
    assert result["scored"] == 0 and np.load(tmp_path / "vectors.npy").shape == (0, 3)


def test_the_stamp_names_the_bank_and_the_settings_but_not_the_images(tmp_path):
    bank = tmp_path / "bank.npz"
    bank.write_bytes(b"one")
    spec = {"op": "predict", "params": {"k": 1}, "inputs": {"images": [{"id": "a"}], "bank": str(bank)}}
    first = kept_scores.predict_stamp(spec)
    assert kept_scores.predict_stamp({**spec, "inputs": {**spec["inputs"], "images": []}}) == first
    assert kept_scores.predict_stamp({**spec, "params": {"k": 2}}) != first
    bank.write_bytes(b"two")
    assert kept_scores.predict_stamp(spec) != first
