"""Shared fixtures and helpers of the tests in this folder."""

import pytest

SIZE = (100, 50)


@pytest.fixture
def folder(tmp_path, make_image):
    for number, name in enumerate(("a.jpg", "b.jpg"), start=1):
        make_image(tmp_path / name, seed=number, size=SIZE)
    return tmp_path
