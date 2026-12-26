from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node, node_json


@needs_node
def test_a_corner_dragged_past_the_opposite_edge_flips_the_box_and_keeps_the_minimum_size():
    # the box collapsed to a sliver at the edge instead of following the pointer
    expression = (
        '[resizeBox([0.2, 0.2, 0.2, 0.2], "se", -0.3, -0.3, 0.01, 0.01),'
        ' resizeBox([0.2, 0.2, 0.2, 0.2], "nw", 0.3, 0.3, 0.01, 0.01),'
        ' resizeBox([0.2, 0.2, 0.2, 0.2], "e", -0.1, 0, 0.01, 0.01),'
        ' resizeBox([0.2, 0.2, 0.2, 0.2], "e", -0.2, 0, 0.01, 0.01),'
        ' resizeBox([0.2, 0.2, 0.2, 0.2], "w", 0.9, 0, 0.01, 0.01),'
        ' resizeBox([0.2, 0.2, 0.2, 0.2], "s", 0, 0.1, 0.01, 0.01)]'
    )
    box_editor = ("components", "boxes", "box-geometry.js")
    flipped, other, same, edge, clamped, grown = node_json(box_editor, "resizeBox", expression)
    assert [round(value, 6) for value in flipped] == [0.1, 0.1, 0.1, 0.1]
    assert [round(value, 6) for value in other] == [0.4, 0.4, 0.1, 0.1]
    assert [round(value, 6) for value in same] == [0.2, 0.2, 0.1, 0.2]
    assert [round(value, 6) for value in edge] == [0.2, 0.2, 0.01, 0.2]
    assert [round(value, 6) for value in clamped] == [0.4, 0.2, 0.6, 0.2]
    assert [round(value, 6) for value in grown] == [0.2, 0.2, 0.2, 0.3]


@needs_node
def test_the_smallest_box_is_six_pixels_of_the_image_and_never_more_than_the_image():
    shown = dom_run(
        ("components", "boxes", "box-geometry.js"),
        """
        return [
          [mod.minW({ size: { width: 600, height: 300 } }), mod.minH({ size: { width: 600, height: 300 } })],
          [mod.minW({ size: { width: 3, height: 3 } }), mod.minH({ size: { width: 3, height: 3 } })],
        ];
        """,
    )
    assert shown == [[0.01, 0.02], [1, 1]]


@needs_node
def test_a_box_is_placed_in_percent_of_the_image():
    shown = dom_run(
        ("components", "boxes", "box-geometry.js"),
        """
        const node = document.createElement("div");
        mod.place(node, [0.1, 0.25, 0.5, 0.125]);
        return [node.style.left, node.style.top, node.style.width, node.style.height];
        """,
    )
    assert shown == ["10%", "25%", "50%", "12.5%"]


@needs_node
def test_a_small_box_keeps_only_its_corners_under_a_mouse_too():
    # the eight handles of a box under 48 px covered most of it, so it could not be moved
    shown = dom_run(
        ("components", "boxes", "box-geometry.js"),
        "return [mod.handlesFor(120, 48, false).length, mod.handlesFor(120, 40, false),"
        " mod.handlesFor(60, 46, true).length];",
    )
    assert shown == [8, ["nw", "ne", "se", "sw"], 8]
