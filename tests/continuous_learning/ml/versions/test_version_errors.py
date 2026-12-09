"""Tests of ml/versions/version_errors.py."""

import pytest

from continuous_learning.core.errors_ml import ErrorsNotAvailable
from continuous_learning.core.workspace import Workspace
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.labels import Labels
from continuous_learning.ml.versions.version_errors import read_view
from continuous_learning.projects.projects import Projects


def test_the_view_of_a_version_that_kept_no_answers_is_not_available(tmp_path):
    with Workspace.open(tmp_path / "ws") as workspace:
        projects = Projects(workspace)
        labels = Labels(projects, Images(projects))
        pid = projects.create("Boxes").id
        with pytest.raises(ErrorsNotAvailable):
            read_view(labels, pid, "detection", 1)
