import pytest

from continuous_learning.core.errors_projects import TypeNotFound
from continuous_learning.core.workspace import Workspace
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.labels import Labels
from continuous_learning.ml.embeddings.heads import MIN_PER_CLASS
from continuous_learning.ml.learning.state import IMAGES_UNIT, learn_state
from continuous_learning.projects.classes import Classes
from continuous_learning.projects.image_records import Candidate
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


def test_every_class_of_an_image_counts_in_a_multi_label_project(tmp_path, make_image):
    with Workspace.open(tmp_path / "ws") as workspace:
        projects = Projects(workspace)
        images = Images(projects)
        labels = Labels(projects, images)
        pid = projects.create("Scenes", multi_label=True).id
        sky, tree = (Classes(projects, labels.count_class).add(pid, name).id for name in ("Sky", "Tree"))
        paths = [make_image(tmp_path / f"{n}.jpg", seed=n, size=(60, 40)) for n in range(MIN_PER_CLASS)]
        images.ingest(pid, [Candidate(p, p.name, "src") for p in paths], lambda *_: None, lambda: False)
        for image_id in images.load(pid):
            labels.set_classes(pid, image_id, [sky, tree], 0)
        state = learn_state(images, labels, pid, "classification")
        assert state.per_class == {sky: MIN_PER_CLASS, tree: MIN_PER_CLASS}
        assert (state.classes_ready, state.can_learn, state.support) == (2, True, MIN_PER_CLASS)
