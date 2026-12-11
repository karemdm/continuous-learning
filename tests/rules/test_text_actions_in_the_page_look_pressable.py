"""A text action in the page or in a dialog body is never a borderless ghost button (#1214, docs/UX.md 5.2).

Ghost buttons are for toolbars, table rows and icon buttons; next to bordered buttons a text-only ghost reads
as a label. These actions are small secondary buttons, and "Manage classes", which opens another page,
is a link.
"""

from pathlib import Path

WEB = Path(__file__).resolve().parents[2] / "src" / "continuous_learning" / "web"
JS = WEB / "static" / "js" / "components"
# file, a piece of the line that makes the button
ACTIONS = [
    ("import-report.js", "onclick: onShowNew"),
    ("model-picker.js", "ui.models.picker.reset"),
    ("learning-curve.js", "ui.models.chart.table"),
    ("run-chart.js", "const toggle ="),
    ("export-dialog.js", "export-other"),
]


def line_of(path: Path, piece: str) -> str:
    return next(text for text in path.read_text(encoding="utf-8").splitlines() if piece in text)


def test_text_actions_are_secondary_buttons():
    for name, piece in ACTIONS:
        line = line_of(JS / name, piece)
        assert "btn-secondary" in line and "btn-ghost" not in line, f"{name}: {line.strip()}"


def test_select_all_is_a_secondary_button():
    line = line_of(WEB / "templates" / "index.html", 'id="select-all"')
    assert "btn-secondary" in line and "btn-ghost" not in line


def test_manage_classes_is_a_link():
    line = line_of(JS / "project-summary.js", "ui.project.manage_classes")
    assert "btn-link" in line and "btn-ghost" not in line
