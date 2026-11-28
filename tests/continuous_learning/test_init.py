import importlib
import importlib.metadata
from unittest import mock

import continuous_learning


def test_version_is_a_string():
    assert isinstance(continuous_learning.__version__, str)
    assert continuous_learning.__version__


def test_version_falls_back_when_not_installed():
    with mock.patch("importlib.metadata.version", side_effect=importlib.metadata.PackageNotFoundError):
        reloaded = importlib.reload(continuous_learning)
        assert reloaded.__version__ == reloaded.FALLBACK_VERSION
    importlib.reload(continuous_learning)
