from tests.continuous_learning.web.page_helpers import needs_node, node_json


@needs_node
def test_a_corner_dragged_past_the_opposite_edge_flips_the_box_and_keeps_the_minimum_size():
    # issue #630: the box collapsed to a sliver at the edge instead of following the pointer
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
