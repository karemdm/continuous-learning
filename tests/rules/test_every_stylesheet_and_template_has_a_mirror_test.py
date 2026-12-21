"""Every stylesheet and every template has a mirror test file, as every module and every script does.

``src/continuous_learning/web/static/css/label-panel.css`` is tested by
``tests/continuous_learning/web/static/css/test_label_panel_css.py``, and ``web/templates/index.html`` by
``tests/continuous_learning/web/templates/test_index_html.py`` (the rule of ``test_layout.py``).

``interface_mirror_allowlist.json`` lists the files that have no test file of their own today. It may only
shrink: a file that gains its test file must leave the list, and a new stylesheet or template needs its test
file from the start.
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "src" / "continuous_learning"
TESTS = ROOT / "tests" / "continuous_learning"
ALLOWLIST = Path(__file__).with_name("interface_mirror_allowlist.json")
FOLDERS = (SOURCE / "web" / "static" / "css", SOURCE / "web" / "templates")


def mirror(path: Path) -> Path:
    """The test file of a stylesheet or template: ``a-b.css`` is tested by ``test_a_b_css.py``.

    Args:
        path: the file under ``src/continuous_learning``.

    Returns:
        The test file in the mirrored folder.
    """
    relative = path.relative_to(SOURCE)
    return TESTS / relative.parent / f"test_{relative.name.replace('-', '_').replace('.', '_')}.py"


def files_without_test() -> set[str]:
    """The stylesheets and templates, relative to ``src/continuous_learning``, that have no mirror test.

    Returns:
        Their paths, with forward slashes.
    """
    return {
        path.relative_to(SOURCE).as_posix()
        for folder in FOLDERS
        for path in sorted(folder.glob("*.*"))
        if not mirror(path).exists()
    }


def test_the_mirror_of_a_stylesheet_follows_the_layout_rule():
    sheet = SOURCE / "web" / "static" / "css" / "label-panel.css"
    assert mirror(sheet) == TESTS / "web" / "static" / "css" / "test_label_panel_css.py"


def test_every_stylesheet_and_template_has_a_mirror_test():
    allowed = set(json.loads(ALLOWLIST.read_text(encoding="utf-8")))
    missing = sorted(files_without_test() - allowed)
    assert not missing, f"add the test_<name>_<extension>.py file in the mirrored tests folder for: {missing}"


def test_the_allowlist_only_shrinks():
    allowed = set(json.loads(ALLOWLIST.read_text(encoding="utf-8")))
    stale = sorted(allowed - files_without_test())
    assert not stale, (
        f"these files have a test file now or are gone: remove them from {ALLOWLIST.name}: {stale}"
    )
