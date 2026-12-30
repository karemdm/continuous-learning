"""Tests of kept_choice."""

from functools import partial

import pytest

from continuous_learning.core.errors_ml import ModelNotFound
from continuous_learning.ml.versions.models import reserve_number, write_card
from continuous_learning.web.api.models.kept_choice import ClearedOut, forget_kept_choice


def forgot(seen, folder, version):
    """Record the call of a clearing function and say a choice was there."""
    seen.append((folder, version))
    return True


def test_a_choice_is_forgotten_only_for_a_version_that_exists(client):
    state = client.app.state
    pid = client.post("/api/projects", json={"name": "P"}).json()["id"]
    state.projects.add_type(pid, "detection")
    project_dir = state.projects.path_of(pid)
    number = reserve_number(project_dir)
    write_card(project_dir, number, {"type": "detection"})
    seen = []
    clear = partial(forgot, seen)
    assert forget_kept_choice(state.images, pid, "detection", number, clear) == ClearedOut(
        model=number, cleared=True
    )
    assert seen == [(project_dir, number)]
    with pytest.raises(ModelNotFound):
        forget_kept_choice(state.images, pid, "detection", 99, clear)
    assert seen == [(project_dir, number)]
