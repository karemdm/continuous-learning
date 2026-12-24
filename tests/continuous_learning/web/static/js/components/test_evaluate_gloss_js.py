# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node, read_static

MODULE = ("components", "evaluate-gloss.js")


@needs_node
def test_the_definitions_are_one_closed_disclosure_with_a_paragraph_each():
    shown = dom_run(
        MODULE,
        """
        const own = document.createElement("p");
        own.textContent = "own";
        const drawn = mod.glossNote("ui.a", own, "ui.b");
        return [drawn.tagName, drawn.open === true, drawn.querySelector("summary").textContent, drawn.querySelectorAll("p").map((p) => p.textContent)];
        """,
    )
    assert shown == ["DETAILS", False, "ui.evaluate.gloss.title", ["ui.a", "own", "ui.b"]]


def test_every_measure_of_evaluate_folds_its_definitions_the_same_way():
    for name in ("evaluate-measure.js", "evaluate-multi.js", "evaluate-boxes.js", "evaluate-masks.js"):
        assert "glossNote(" in read_static("js", "components", name), name
