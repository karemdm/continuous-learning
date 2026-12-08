"""A person never accepts a suggestion they did not see.

A new version can land while a person reviews (by a click or by learning on its own): it replaces the stored
suggestion under the same id ``s1`` and does not change ``rev``. An answer carries the run of the suggestion
the screen showed; when the stored one comes from another run, the answer is refused and nothing is written,
so the label never holds a class that the person did not see. The anomaly and segmentation types share the
guard.
"""

import numpy as np
import pytest

from continuous_learning.core.errors_ml import SuggestionChanged
from continuous_learning.core.storage import write_json
from continuous_learning.core.workspace import Workspace
from continuous_learning.data.media.image_records import ImageRecord
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.classes.review import ACTIONS, CORRECT, ReviewOp
from continuous_learning.labeling.labels import Labels
from continuous_learning.labeling.shapes.mask_review import MaskGuess
from continuous_learning.projects.classes import Classes
from continuous_learning.projects.projects import Projects

IMAGE = "a" * 16


@pytest.fixture
def setup(tmp_path):
    with Workspace.open(tmp_path / "ws") as workspace:
        projects = Projects(workspace)
        project = projects.create("P")
        classes = Classes(projects)
        for name in ("A", "B", "C"):
            classes.add(project.id, name)
        record = ImageRecord(IMAGE, "a.jpg", (), ".jpg", "x", 1, 1, 1, "2026-01-01", "g")
        write_json(
            projects.path_of(project.id) / "images.json",
            {"format_version": 1, "images": {IMAGE: record.to_json()}},
        )
        yield Labels(projects, Images(projects)), project.id


def guess(class_id, model, run):
    return {"class": class_id, "score": 0.9, "level": "likely", "model": model, "run": run}


@pytest.mark.parametrize("action", ACTIONS)
def test_an_answer_to_a_replaced_suggestion_writes_nothing(setup, action):
    labels, pid = setup
    labels.suggest_many(pid, [(IMAGE, guess("c001", 2, "j0002"))])
    labels.suggest_many(pid, [(IMAGE, guess("c002", 3, "j0003"))])  # m3 lands; the screen still shows m2
    before = labels.get(pid, IMAGE)
    op = ReviewOp("s1", action, "c003" if action == CORRECT else None)
    with pytest.raises(SuggestionChanged):
        labels.review(pid, IMAGE, before.rev, [op], run="j0002")
    after = labels.get(pid, IMAGE)
    assert after == before
    assert after.class_label is None and after.rejected_suggestions == ()


@pytest.mark.parametrize("action", ACTIONS)
def test_an_answer_to_a_replaced_anomaly_suggestion_writes_nothing(setup, action):
    labels, pid = setup
    labels.projects.add_type(pid, "anomaly")
    found = labels.projects.get(pid).classes_of("anomaly")
    normal = next(item.id for item in found if item.reserved)
    defect = next(item.id for item in found if not item.reserved)
    labels.suggest_many(pid, [(IMAGE, guess(defect, 2, "j0002"))], annotation_type="anomaly")
    labels.suggest_many(pid, [(IMAGE, guess(normal, 3, "j0003"))], annotation_type="anomaly")
    before = labels.get(pid, IMAGE, annotation_type="anomaly")
    op = ReviewOp("s1", action, normal if action == CORRECT else None)
    with pytest.raises(SuggestionChanged):
        labels.review(pid, IMAGE, before.rev, [op], annotation_type="anomaly", run="j0002")
    after = labels.get(pid, IMAGE, annotation_type="anomaly")
    assert after == before
    assert after.class_label is None and after.rejected_suggestions == ()


@pytest.mark.parametrize("action", ACTIONS)
def test_an_answer_to_a_replaced_mask_suggestion_writes_nothing(setup, action):
    labels, pid = setup
    labels.projects.add_type(pid, "segmentation")
    Classes(labels.projects).add(pid, "Cell", annotation_type="segmentation")
    first = [MaskGuess("c004", np.ones((1, 1), dtype=bool), 0.9, "likely")]
    labels.suggest_masks_many(pid, [(IMAGE, first, 2, "j0002")], kind="mask", annotation_type="segmentation")
    labels.suggest_masks_many(pid, [(IMAGE, first, 3, "j0003")], kind="mask", annotation_type="segmentation")
    before = labels.get(pid, IMAGE, annotation_type="segmentation")
    op = ReviewOp("s1", action, "c004" if action == CORRECT else None)
    with pytest.raises(SuggestionChanged):
        labels.review(pid, IMAGE, before.rev, [op], annotation_type="segmentation", run="j0002")
    after = labels.get(pid, IMAGE, annotation_type="segmentation")
    assert after == before
    assert after.objects == () and after.rejected_suggestions == ()
