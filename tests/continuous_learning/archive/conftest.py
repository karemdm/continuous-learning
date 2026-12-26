"""Fixtures of the archive tests: a project with a version, labels, images kept to measure and a tag."""

import pytest

from continuous_learning.archive import scrub
from continuous_learning.archive.scrub import user_names
from continuous_learning.data.media.tags import Tags
from continuous_learning.labeling.classes.summaries import ClassImport

FAKE_USER = "ana-test-user"


@pytest.fixture
def kit(auto_kit, tmp_path, monkeypatch):
    """A project with a version, labels, images kept to measure and a tag, imported from a folder named after
    a user (``ana-test-user``), so its paths name that user."""
    monkeypatch.setattr(scrub, "user_names", lambda: (*user_names(), FAKE_USER))
    auto_kit.folder = tmp_path / "Users" / FAKE_USER / "Pictures"
    auto_kit.ready()
    extra = auto_kit.add(2)
    for image_id in extra[:2]:
        auto_kit.labels.import_references(
            auto_kit.pid, [ClassImport(image_id, auto_kit.class_ids[0])], "measure_some"
        )
    Tags(auto_kit.projects).add(auto_kit.pid, extra[:3], "sunny")
    return auto_kit
