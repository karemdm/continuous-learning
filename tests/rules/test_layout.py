"""Every module with code has a mirror test file, and every test file mirrors a module.

The rule: ``src/continuous_learning/<folders>/x.py`` is tested by
``tests/continuous_learning/<folders>/test_x.py``, and ``__init__.py`` by ``test_init.py`` in the same
folder. A test of a script, ``test_x_js.py``, mirrors ``x.js`` (a dash in the name of the script is an
underscore). A module that only has a docstring, imports or ``__all__`` needs no mirror.

``EXEMPT`` lists, explicitly, the modules that need no mirror test (paths relative to
``src/continuous_learning``). Keep it short and justified.
"""

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "src" / "continuous_learning"
TESTS = ROOT / "tests" / "continuous_learning"

# __main__.py only calls cli.main(), which test_cli.py covers
EXEMPT: set[str] = {"__main__.py"}


def _has_code(path: Path) -> bool:
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):  # docstring
            continue
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and "__all__" in ast.unparse(node):
            continue
        return True
    return False


def _mirror(path: Path) -> Path:
    relative = path.relative_to(SOURCE)
    name = "init" if relative.name == "__init__.py" else relative.stem
    return TESTS / relative.parent / f"test_{name}.py"


def _source_for(test: Path) -> Path:
    relative = test.relative_to(TESTS)
    stem = relative.stem.removeprefix("test_")
    if stem == "init":
        return SOURCE / relative.parent / "__init__.py"
    if stem.endswith("_js"):  # test_<module>_js.py checks static/.../<module>.js
        return SOURCE / relative.parent / f"{stem.removesuffix('_js').replace('_', '-')}.js"
    return SOURCE / relative.parent / f"{stem}.py"


def _without_mirror() -> set[str]:
    return {
        path.relative_to(SOURCE).as_posix()
        for path in sorted(SOURCE.rglob("*.py"))
        if _has_code(path) and not _mirror(path).exists()
    } - EXEMPT


def _orphan_tests() -> set[str]:
    return {
        test.relative_to(TESTS).as_posix()
        for test in sorted(TESTS.rglob("test_*.py"))
        if not _source_for(test).exists()
    }


def test_every_module_with_code_has_a_mirror_test():
    missing = sorted(_without_mirror())
    assert not missing, f"add tests/continuous_learning/<folders>/test_<name>.py for: {missing}"


def test_every_test_file_mirrors_a_module():
    orphans = sorted(_orphan_tests())
    assert not orphans, f"test files without a module in src/continuous_learning: {orphans}"


def test_exempt_entries_exist():
    stale = sorted(name for name in EXEMPT if not (SOURCE / name).exists())
    assert not stale, f"removed modules: remove from EXEMPT: {stale}"
