"""Workers import their neighbours as top-level modules (``import _common``), because they run as scripts.

A test that imports a worker module as part of the package has no such path, so ``_common`` is loaded once
here with the workers folder on the path, and stays in ``sys.modules`` for the workers that ask for it.
"""

import sys
from pathlib import Path

from continuous_learning.ml.core.runner import RUN_SCRIPT

WORKERS = str(Path(RUN_SCRIPT).parent)

sys.path.insert(0, WORKERS)
try:
    import _common  # noqa: F401
finally:
    sys.path.remove(WORKERS)
