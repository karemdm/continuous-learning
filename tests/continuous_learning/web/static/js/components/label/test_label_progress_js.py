# ruff: noqa: E501 (lines of JavaScript)
import json
import re

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node, read_label_css, read_static

from continuous_learning.web.pages import STATIC_DIR

MODULE = ("components", "label", "label-progress.js")
PROGRESS_URL = json.dumps(STATIC_DIR.joinpath("js", "shell", "progress.js").as_uri())


@needs_node
def test_the_label_header_says_the_progress_with_the_shared_sentence():
    shown = dom_run(
        MODULE,
        f"""
        const progress = await import({PROGRESS_URL});
        const block = mod.createLabelProgress({{ classes: [] }});
        block.update({{ total_images: 15, labeled: 9, unlabeled: 6, per_class: {{}} }});
        const bar = block.element.querySelector(".progress-bar");
        const sentence = progress.progressSentence(9, 15);
        const text = () => block.element.querySelector(".progress-text").textContent;
        const plain = [bar.getAttribute("aria-valuetext") === sentence, text() === sentence];
        block.update({{ total_images: 9, labeled: 9, unlabeled: 0, kept: 13, per_class: {{}} }});
        return [...plain, text() === `${{progress.progressSentence(9, 9)}} · ui.data.count.references`];
        """,
    )
    # the images kept to measure are said next to the count, so 100% does not read as every image
    assert shown == [True, True, True]


def test_the_other_screens_say_the_progress_with_the_same_function():
    # Overview, Data and the task list are whole screens: they share shell/progress.js and none divides on its own
    for parts in (
        ("components", "task-list.js"),
        ("components", "data", "data-paint.js"),
        ("components", "project-summary.js"),
    ):
        source = read_static("js", *parts)
        assert "shell/progress.js" in source, parts
        assert not re.search(r"formatPercent\([^)]*/ ", source), parts
    texts_en = json.loads((STATIC_DIR.parents[1] / "i18n" / "en.json").read_text(encoding="utf-8"))
    assert "{progress}" in texts_en["ui.data.context"] and "ui.tasks.progress" not in texts_en


@needs_node
def test_the_header_progress_bar_fills_to_the_labeled_share_in_every_type():
    """The bar beside "9 of 15 labeled (60%)" stayed empty when no class was counted (No object)."""
    shown = dom_run(
        MODULE,
        """
        const block = mod.createLabelProgress({ classes: [{ id: "c1", name: "Cat", color: "#f00" }] });
        const fill = (summary) => {
          block.update(summary);
          const part = block.element.querySelector(".progress-fill");
          return [part.style.cssText, part.children.map((seg) => [seg.className, seg.style.cssText.split("flex-grow: ")[1]])];
        };
        return [
          fill({ total_images: 15, labeled: 9, unlabeled: 6, per_class: {} }),
          fill({ total_images: 15, labeled: 9, unlabeled: 6, per_class: { c1: 4 } }),
          fill({ total_images: 0, labeled: 0, unlabeled: 0, per_class: {} }),
        ];
        """,
    )
    assert shown[0] == ["inline-size: 60%", [["progress-seg progress-plain", "9"]]]
    assert shown[1] == ["inline-size: 60%", [["progress-seg", "4"], ["progress-seg progress-plain", "5"]]]
    assert shown[2] == ["inline-size: 0%", []]
    css = read_label_css()
    assert ".progress-fill { display: flex; flex: none; min-inline-size: 4px; overflow: hidden; }" in css
    assert ".progress-plain { --c: var(--brand); }" in css  # a token: right in the light and the dark theme
