import pytest

from continuous_learning.core.errors_projects import TypeNotFound
from continuous_learning.core.workspace import Workspace
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.labels import Labels
from continuous_learning.ml.learning.learn_state import IMAGES_UNIT, learn_state
from continuous_learning.projects.projects import Projects


def test_a_project_without_labels_cannot_learn_and_has_no_model(tmp_path):
    with Workspace.open(tmp_path / "ws") as workspace:
        projects = Projects(workspace)
        images = Images(projects)
        labels = Labels(projects, images)
        pid = projects.create("Flowers").id
        state = learn_state(images, labels, pid, "classification")
        assert (state.can_learn, state.support, state.latest, state.new_since_last) == (False, 0, None, 0)
        assert state.unit == IMAGES_UNIT
        with pytest.raises(TypeNotFound):
            learn_state(images, labels, pid, "detection")
