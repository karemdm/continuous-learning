"""The vendored DEIMv2 modules import each other as the package ``deimv2`` of the workers folder."""

import sys
from pathlib import Path

import pytest

from continuous_learning.ml.core.runner import RUN_SCRIPT

WORKERS = str(Path(RUN_SCRIPT).parent)
if WORKERS not in sys.path:
    sys.path.insert(0, WORKERS)

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
pytest.importorskip("scipy")
