"""Shared fixtures and helpers of the tests in this folder."""

import pytest


@pytest.fixture
def pid(stack):
    return stack[0].create("Tiles").id
