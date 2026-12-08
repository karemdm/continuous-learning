import inspect
import re

from continuous_learning.core import errors_install as module
from continuous_learning.core.errors import AppError, texts


def test_every_class_of_the_module_is_an_app_error():
    classes = [
        item for _, item in inspect.getmembers(module, inspect.isclass) if item.__module__ == module.__name__
    ]
    assert classes
    assert all(issubclass(item, AppError) for item in classes)


def test_every_code_of_the_module_has_a_text_in_both_languages():
    codes = re.findall(r'super\(\).__init__\(\s*"([a-z_]+)"', inspect.getsource(module))
    assert codes
    for lang in ("pt", "en"):
        assert all(f"error.{code}" in texts(lang) for code in codes)
