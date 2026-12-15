import json

from tests.continuous_learning.web.page_helpers import read_static

from continuous_learning.web.pages import STATIC_DIR


def test_the_model_line_of_data_and_label_changes_the_version_with_the_make_current_flow():
    """Change version picks an earlier version without learning again, through Make current (#1359)."""
    fold = read_static("js", "components", "learn-fold.js")
    panel = read_static("js", "components", "learn-panel.js")
    # the same flow and dialog as Models > Versions: no second way to make a version current
    assert 'import { confirmMakeCurrent, makeCurrent } from "./version-actions.js";' in fold
    assert "/current" not in fold and "method:" not in fold
    assert "referenceCell(card)" in fold and 'el("span", { text: t("ui.models.versions.current") })' in fold
    assert 'el("div", { class: "learn-fold-row", hidden: true }, s.folded, s.switcher.element)' in panel
    assert "s.onLearned(null);" in panel  # Data and Label read the suggestions again
    # a version older than the newest writes the suggestions: the line says so
    assert "current !== null && newest !== undefined && current !== newest" in fold
    for name in ("en", "pt"):
        words = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{name}.json").read_text(encoding="utf-8"))
        assert "{newest}" in words["ui.learn.switch.earlier"] and words["ui.learn.switch"]
