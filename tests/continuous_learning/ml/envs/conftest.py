"""Helpers shared by the environment tests: a fake virtual environment and a job context."""

import sys

from continuous_learning.ml.envs.envs import venv_python


class Context:
    """A job context that records the progress."""

    job_id = "j0001"

    def __init__(self):
        self.steps = []

    def progress(self, done, total, unit="items", phase=None):
        self.steps.append((done, total, unit))

    def cancelled(self):
        return False


def fake_venv(folder, with_pip=True):
    """Make an empty virtual environment in ``folder``, with an empty pip if asked; give its Python."""
    python = venv_python(folder)
    python.parent.mkdir(parents=True, exist_ok=True)
    python.write_bytes(b"")
    (folder / "pyvenv.cfg").write_text("home = x\n", encoding="utf-8")
    if with_pip:
        posix = folder / "lib" / "python3.12" / "site-packages"
        site = folder / "Lib" / "site-packages" if sys.platform == "win32" else posix
        (site / "pip").mkdir(parents=True)
        (site / "pip" / "__init__.py").write_text("", encoding="utf-8")
    return python
