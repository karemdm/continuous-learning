"""Loading the downloaded DEIMv2 code: every file checked first, then imported unchanged."""

import hashlib
import sys
from pathlib import Path

import pytest

from continuous_learning.ml.core.runner import RUN_SCRIPT

WORKERS = str(Path(RUN_SCRIPT).parent)
if WORKERS not in sys.path:
    sys.path.insert(0, WORKERS)
import _deimv2_code  # noqa: E402

NET = b"""from ..core import register
from ..misc.dist_utils import get_world_size, is_dist_available_and_initialized
from .parts import WIDTH


@register()
class Net:
    width = WIDTH
    world = get_world_size()
    distributed = is_dist_available_and_initialized()
"""


@pytest.fixture
def code(tmp_path):
    """A small package laid out as the repository of the authors, and the hashes of its files."""
    folder = tmp_path / "engine" / "deim"
    folder.mkdir(parents=True)
    (folder / "net.py").write_bytes(NET)
    (folder / "parts.py").write_bytes(b"WIDTH = 7\n")
    files = {
        f"engine/deim/{name}": hashlib.sha256((folder / name).read_bytes()).hexdigest()
        for name in ("net.py", "parts.py")
    }
    yield tmp_path, files
    for name in [name for name in sys.modules if name.startswith(_deimv2_code.PACKAGE)]:
        del sys.modules[name]


def test_the_code_is_imported_unchanged_with_the_registry_and_the_run_of_one_process(code):
    root, files = code
    _deimv2_code.load(root, files)
    net = _deimv2_code.module("deim.net").Net
    assert (net.width, net.world, net.distributed) == (7, 1, False)


def test_a_changed_file_is_refused_before_anything_is_imported(code):
    root, files = code
    (root / "engine" / "deim" / "parts.py").write_bytes(b"WIDTH = 8\n")
    with pytest.raises(_deimv2_code.CodeMismatch, match="not the pinned one"):
        _deimv2_code.load(root, files)
    assert _deimv2_code.PACKAGE not in sys.modules


def test_the_code_of_another_folder_replaces_the_one_loaded_before(code, tmp_path):
    root, files = code
    _deimv2_code.load(root, files)
    first = _deimv2_code.module("deim.net")
    other = tmp_path / "other"
    (other / "engine").mkdir(parents=True)
    (root / "engine" / "deim").rename(other / "engine" / "deim")
    _deimv2_code.load(other, files)
    assert _deimv2_code.module("deim.net") is not first
    _deimv2_code.load(other, files)  # the same folder again: nothing is imported again
    assert _deimv2_code.module("deim.net").Net.width == 7


def test_a_missing_file_is_refused(code):
    root, files = code
    with pytest.raises(_deimv2_code.CodeMismatch, match="missing"):
        _deimv2_code.load(root, {**files, "engine/deim/gone.py": "0" * 64})
