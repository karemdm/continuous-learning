from tests.continuous_learning.web.page_helpers import needs_node, node_json


@needs_node
def test_a_mask_gets_an_outline_that_is_the_same_width_on_screen_at_any_zoom():
    expression = (
        "(() => { const values = Uint8Array.from([1, 1, 1, 1, 1, 1, 1, 1, 1]);"
        " const edges = [];"
        " for (let row = 0; row < 3; row += 1) { for (let column = 0; column < 3; column += 1) {"
        " edges.push(onEdge(values, 3, 3, column, row, 1)); } }"
        " const hole = Uint8Array.from([1, 1, 1, 1, 0, 1, 1, 1, 1]);"
        " return [edges, onEdge(hole, 3, 3, 0, 0, 1), edgeWidth(640, 640), edgeWidth(4096, 800),"
        " edgeWidth(640, 0), edgeWidth(100, 1000)]; })()"
    )
    shown = node_json(("components", "shapes", "mask-layer.js"), "edgeWidth, onEdge", expression)
    assert shown[0] == [True] * 4 + [False] + [True] * 4  # in a 3 x 3 box only the middle is inside
    assert shown[1:] == [True, 2, 8, 960, 1]
