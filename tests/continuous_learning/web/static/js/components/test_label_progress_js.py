import json
import re

from tests.continuous_learning.web.page_helpers import read_label_css, read_static

from continuous_learning.web.pages import STATIC_DIR


def test_every_screen_says_the_progress_with_the_same_function():
    # Overview, Label, Data and the task list share shell/progress.js; none divides on its own
    for parts in (
        ("components", "label-progress.js"),
        ("components", "task-list.js"),
        ("components", "data", "data-paint.js"),
        ("components", "project-summary.js"),
    ):
        source = read_static("js", *parts)
        assert "shell/progress.js" in source, parts
        assert not re.search(r"formatPercent\([^)]*/ ", source), parts
    texts_en = json.loads((STATIC_DIR.parents[1] / "i18n" / "en.json").read_text(encoding="utf-8"))
    assert "{progress}" in texts_en["ui.data.context"] and "ui.tasks.progress" not in texts_en


def test_the_header_progress_bar_fills_to_the_labeled_share_in_every_type():
    """The bar beside "9 of 15 labeled (60%)" stayed empty when no class was counted (No object, #1297)."""
    progress = read_static("js", "components", "label-progress.js")
    assert "const share = total > 0 ? Math.min(100, (100 * labeled) / total) : 0;" in progress
    assert '{ class: "progress-fill", style: `inline-size: ${share}%`' in progress
    assert "const plain = Math.max(0, labeled - counted);" in progress
    assert 'class: "progress-seg progress-plain"' in progress
    css = read_label_css()
    assert ".progress-fill { display: flex; flex: none; min-inline-size: 4px; overflow: hidden; }" in css
    assert ".progress-plain { --c: var(--brand); }" in css  # a token: right in the light and the dark theme
