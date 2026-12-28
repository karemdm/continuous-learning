"""The ROC curve of the Threshold card of Evaluate."""

# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node, node_json

MODULE = ("components", "evaluate-roc.js")
CURVE = "{flagged: [0, 0, 0.5, 1], found: [0, 0.5, 1, 1]}"


@needs_node
def test_the_curve_runs_from_the_bottom_left_to_the_top_right_and_the_table_keeps_both_ends():
    drawing, rows, many = node_json(
        MODULE,
        "rocDrawing, rocRows",
        f"[rocDrawing({CURVE}, [{{flagged: 0, found: 0.5}}]), rocRows({CURVE}),"
        " rocRows({flagged: Array.from({length: 101}, (_, i) => i / 100), found: Array.from({length: 101}, (_, i) => i / 100)})]",
    )
    points = [tuple(float(v) for v in pair.split(",")) for pair in drawing["line"].split(" ")]
    assert points[0] == (40, 208) and points[-1] == (308, 12)  # (0, 0) bottom left, (1, 1) top right
    assert drawing["marks"] == [{"x": 40, "y": 110}]
    assert rows == [[0, 0], [0, 0.5], [0.5, 1], [1, 1]]
    assert len(many) == 11 and many[0] == [0, 0] and many[-1] == [1, 1]


@needs_node
def test_the_marked_thresholds_are_drawn_with_their_names_and_one_without_shares_is_skipped():
    found = dom_run(
        MODULE,
        f"""
        const share = (value) => ({{ value }});
        const marks = [{{ label: "Now", at: {{ defects_found: share(1), normal_flagged: share(0.5) }} }}, {{ label: "Preview", at: undefined }}];
        const node = mod.drawRoc({CURVE}, marks);
        return [node.localName, node.querySelectorAll("circle").length, node.querySelectorAll(".pr-point-label").map((n) => n.textContent),
          node.querySelectorAll("tbody tr").length, node.querySelector("summary").textContent];
        """,
    )
    assert found == ["details", 1, ["Now"], 4, "ui.threshold.roc"]
