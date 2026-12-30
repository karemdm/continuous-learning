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
    assert points[0] == (56, 240) and points[-1] == (544, 16)  # (0, 0) bottom left, (1, 1) top right
    assert drawing["marks"] == [{"x": 56, "y": 128}]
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


@needs_node
def test_the_box_follows_the_width_of_the_card_and_keeps_a_readable_height():
    narrow, wide, huge = node_json(MODULE, "rocBox", "[rocBox(320), rocBox(560), rocBox(1400)]")
    assert (narrow["width"], narrow["height"]) == (320, 240)
    assert (wide["width"], wide["height"]) == (560, 308)
    assert (huge["width"], huge["height"]) == (1400, 360)


@needs_node
def test_a_name_never_sits_on_the_curve_it_goes_above_left_else_below_right():
    middle, corner, second = node_json(
        MODULE,
        "rocBox, rocLabelPlace",
        """(() => {
          const box = rocBox(560);
          const first = rocLabelPlace({x: 300, y: 150}, "Now", box);
          return [first, rocLabelPlace({x: 60, y: 30}, "Now", box), rocLabelPlace({x: 300, y: 150}, "Preview", box, [first])];
        })()""",
    )
    assert middle["x"] + middle["width"] <= 300 and middle["y"] < 150  # above and to the left of the point
    assert corner["x"] > 60 and corner["y"] > 30  # no room above-left: below and to the right
    assert second["y"] <= middle["y"] - 14  # a second name moves a line away instead of covering the first
