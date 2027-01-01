# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "measure-tile.js")


@needs_node
def test_the_tile_gives_the_value_under_its_name_then_the_interval_n_and_what_the_score_is():
    shown = dom_run(
        MODULE,
        """
        const estimate = { value: 0.52, low: 0.37, high: 0.66 };
        const parts = (node) => [...node.children].map((child) => child.getAttribute("class"));
        const macro = mod.measureTile("Macro-F1", estimate, "36 images", { key: "macro_f1" });
        const boxes = mod.measureTile("mAP50", estimate, "12 images, 40 boxes");
        return { macro: parts(macro), hint: macro.querySelector(".metric-hint").textContent, value: macro.querySelector(".metric-value").textContent,
          boxes: parts(boxes) };
        """,
    )
    assert shown["macro"] == [
        "metric-label",
        "metric-value",
        "metric-range",
        "interval-bar",
        "metric-note muted",
        "metric-note metric-hint muted",
    ]
    assert shown["hint"] == "ui.evaluate.hint.macro" and shown["value"] == "0.52"
    # a number of boxes has no line of its own: the same tile without it
    assert shown["boxes"] == [
        "metric-label",
        "metric-value",
        "metric-range",
        "interval-bar",
        "metric-note muted",
    ]
