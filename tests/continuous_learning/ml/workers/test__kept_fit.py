import numpy as np
from tests.continuous_learning.ml.workers.conftest import load_worker

kept_fit = load_worker("_kept_fit")

IDS = ["a", "b", "c", "d"]
GROUPS = ["g1", "g1", "g2", "g3"]


class Session:
    def __init__(self, stop_after=None):
        self.steps = []
        self.stop_after = stop_after

    def progress(self, phase, done, total, kept=0):
        self.steps.append((phase, done, total, kept))

    def cancelled(self):
        return self.stop_after is not None and len(self.steps) > self.stop_after


def leave_out(tmp_path, session, stamp="s1", groups=GROUPS):
    asked = []

    def score_group(members):
        asked.append(members)
        return [float(index + 1) for index in members]

    scores = kept_fit.leave_one_group_out(session, tmp_path, stamp, IDS, groups, score_group)
    return scores, asked


def test_every_group_is_scored_once_and_each_score_kept(tmp_path):
    session = Session()
    scores, asked = leave_out(tmp_path, session)
    assert asked == [[0, 1], [2], [3]] and scores.tolist() == [1.0, 2.0, 3.0, 4.0]
    assert session.steps == [("normal_scores", done, 4, 0) for done in (0, 2, 3, 4)]
    assert sorted(path.name for path in (tmp_path / kept_fit.SCORED_DIR).iterdir()) == [
        f"{image_id}.npz" for image_id in IDS
    ]


def test_a_job_that_resumes_scores_only_the_groups_left(tmp_path):
    leave_out(tmp_path, Session(stop_after=1))  # stopped after the first group
    session = Session()
    scores, asked = leave_out(tmp_path, session)
    assert asked == [[2], [3]] and scores.tolist() == [1.0, 2.0, 3.0, 4.0]
    assert session.steps[0] == ("normal_scores", 2, 4, 2)
    _, asked = leave_out(tmp_path, Session(), stamp="s2")  # other images or settings: nothing kept
    assert asked == [[0, 1], [2], [3]]


def test_one_group_scores_nothing(tmp_path):
    scores, asked = leave_out(tmp_path, Session(), groups=["g"] * 4)
    assert scores.shape == (0,) and asked == []


def test_the_bank_is_kept_for_the_same_inputs_and_images_only(tmp_path):
    kept_fit.save_bank(tmp_path, "s1", mean=np.ones(2, np.float32), ids=np.asarray(["a", "b"]))
    bank = kept_fit.kept_bank(tmp_path, "s1", ["a", "b"])
    assert bank is not None and bank["mean"].tolist() == [1.0, 1.0]
    assert kept_fit.kept_bank(tmp_path, "s2", ["a", "b"]) is None
    assert kept_fit.kept_bank(tmp_path, "s1", ["a"]) is None  # an image could not be read this time
    (tmp_path / "bank.npz").write_bytes(b"cut")
    assert kept_fit.kept_bank(tmp_path, "s1", ["a", "b"]) is None
    assert kept_fit.kept_bank(tmp_path / "none", "s1", ["a", "b"]) is None
