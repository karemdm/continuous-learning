"""The two checks every ``errors_*`` module has to pass, written once for the mirror test files."""

import inspect
import re
from types import ModuleType

import pytest

from continuous_learning.core.errors import AppError, texts


def classes_are_app_errors(module: ModuleType) -> None:
    """Every class defined in ``module`` is an ``AppError``."""
    classes = [
        item for _, item in inspect.getmembers(module, inspect.isclass) if item.__module__ == module.__name__
    ]
    assert classes
    assert all(issubclass(item, AppError) for item in classes)


def codes_have_texts(module: ModuleType) -> None:
    """Every code the module raises has a text in pt and en."""
    codes = re.findall(r'super\(\).__init__\(\s*"([a-z_]+)"', inspect.getsource(module))
    assert codes
    for lang in ("pt", "en"):
        assert all(f"error.{code}" in texts(lang) for code in codes)


@pytest.fixture
def check_error_classes():
    """``check_error_classes(module)``: every class of the module is an ``AppError``."""
    return classes_are_app_errors


@pytest.fixture
def check_error_codes():
    """``check_error_codes(module)``: every code of the module has a text in both languages."""
    return codes_have_texts
