"""The pre-commit hook runs the tests of the changed files (tools/changed_tests.py)."""

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("changed_tests", ROOT / "tools" / "changed_tests.py")
assert SPEC is not None and SPEC.loader is not None
changed_tests = importlib.util.module_from_spec(SPEC)
sys.modules["changed_tests"] = changed_tests
SPEC.loader.exec_module(changed_tests)


def test_a_module_runs_its_mirror_test_and_the_rules():
    assert changed_tests.select(["src/continuous_learning/labeling/labels.py"]) == [
        "tests/continuous_learning/labeling/test_labels.py",
        "tests/rules",
    ]


def test_windows_separators_and_packages_are_understood():
    assert changed_tests.select(
        [r"src\continuous_learning\web\pages.py", "src/continuous_learning/__init__.py"]
    ) == [
        "tests/continuous_learning/test_init.py",
        "tests/continuous_learning/web/test_pages.py",
        "tests/rules",
    ]


def test_a_test_file_runs_itself():
    assert changed_tests.select(["tests/continuous_learning/data/test_images.py"])[0] == (
        "tests/continuous_learning/data/test_images.py"
    )


def test_interface_files_run_the_page_tests():
    selected = changed_tests.select(
        ["src/continuous_learning/web/static/js/main.js", "src/continuous_learning/i18n/pt.json"]
    )
    assert selected == ["tests/continuous_learning/web/test_pages.py", "tests/rules"]


def test_configuration_runs_everything():
    assert changed_tests.select(["README.md", "pyproject.toml"]) == ["tests"]


def test_files_outside_code_run_nothing():
    assert changed_tests.select(["README.md", "docs/UX.md"]) == []


def test_a_module_without_test_still_runs_the_rules():
    assert changed_tests.select(["src/continuous_learning/brand_new.py"]) == ["tests/rules"]


def test_main_skips_pytest_when_nothing_is_concerned(capsys):
    assert changed_tests.main(["CHANGELOG.md"]) == 0
    assert "No test" in capsys.readouterr().out
