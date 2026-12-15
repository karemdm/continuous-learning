"""Run only the tests of the files a commit changes (the pytest hook of pre-commit).

The tests mirror the source (``src/continuous_learning/x/y.py`` is tested by
``tests/continuous_learning/x/test_y.py``), so a changed module maps to its test file and a changed test file
runs itself. The rules in ``tests/rules`` always run: they are fast and check the whole repository. A change
to the interface (templates, scripts, styles, texts) runs the page tests
(``tests/continuous_learning/web``); a change to the configuration runs every test.
CI always runs the whole suite.

Usage (pre-commit passes the staged files): ``python tools/dev/changed_tests.py FILE...``
"""

import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = Path("src/continuous_learning")
TESTS = Path("tests/continuous_learning")
RULES = Path("tests/rules")
EVERYTHING = Path("tests")
# Files whose change can affect any test.
RUN_ALL = {"pyproject.toml", ".pre-commit-config.yaml", "tests/conftest.py", "tools/dev/changed_tests.py"}
# Interface files (templates, static files, texts): the page tests (test_pages.py and the tests of static/ and
# templates/) and the rules (contrast, i18n) cover them.
INTERFACE = (SOURCE / "web" / "static", SOURCE / "web" / "templates", SOURCE / "i18n")
PAGE_TESTS = TESTS / "web"


def mirror_test(path: Path) -> Path | None:
    """Give the test file of a changed file.

    Args:
        path: a changed file, relative to the repository root.

    Returns:
        The test file that covers it, or None when no test file maps to it.
    """
    if path.parts[:2] == ("tests", "continuous_learning") and path.name.startswith("test_"):
        return path
    if path.suffix != ".py" or not path.is_relative_to(SOURCE):
        return None
    relative = path.relative_to(SOURCE)
    name = "init" if relative.name == "__init__.py" else relative.stem
    return TESTS / relative.parent / f"test_{name}.py"


def select(changed: Sequence[str]) -> list[str]:
    r"""Choose the tests to run for a set of changed files.

    Args:
        changed: the changed files, relative to the repository root (``/`` or ``\`` separators).

    Returns:
        The test paths to give to pytest, in a stable order; empty when no test is concerned.
    """
    paths = [Path(name.replace("\\", "/")) for name in changed]
    if any(path.as_posix() in RUN_ALL for path in paths):
        return [EVERYTHING.as_posix()]
    selected: set[Path] = set()
    for path in paths:
        test = mirror_test(path)
        if test is not None:
            selected.add(test)
        elif path.is_relative_to(RULES) or path.name == "conftest.py":
            selected.add(path.parent)
        elif any(path.is_relative_to(folder) for folder in INTERFACE):
            selected.add(PAGE_TESTS)
    existing = {path for path in selected if (ROOT / path).exists()}
    if not existing and not any(
        path.is_relative_to(Path("src")) or path.is_relative_to(EVERYTHING) for path in paths
    ):
        return []
    return sorted({*(path.as_posix() for path in existing), RULES.as_posix()})


def main(argv: Sequence[str] | None = None) -> int:
    """Run pytest on the tests of the changed files.

    Args:
        argv: the changed files; None reads ``sys.argv``.

    Returns:
        The exit code of pytest, or 0 when there is nothing to run.
    """
    changed = list(sys.argv[1:] if argv is None else argv)
    targets = select(changed)
    if not targets:
        print("No test concerns the changed files.")
        return 0
    command = [sys.executable, "-m", "pytest", "-q", "-m", "not integration", *targets]
    return subprocess.run(command, cwd=ROOT, check=False).returncode


if __name__ == "__main__":
    sys.exit(main())
