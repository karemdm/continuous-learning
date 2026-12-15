from tests.continuous_learning.web.page_helpers import needs_node, node_json, read_static

QUERY = ("components", "shapes", "polygon-query.js")


@needs_node
def test_a_row_of_the_shapes_list_gives_the_size_and_its_tooltip_adds_the_points():
    """The points and the size did not fit one line of the side panel: the points went to the tooltip."""
    state = "{size: {width: 1000, height: 500}}"
    polygon = "{kind: 'polygon', bbox: [0, 0, 0.612, 0.572], points: Array(12).fill([0, 0])}"
    mask = "{kind: 'mask', bbox: [0, 0, 0.5, 0.5]}"
    calls = f"sizeText({state}, {polygon}), detailText({state}, {polygon}), detailText({state}, {mask})"
    expression = f"[{calls}]"
    row, tooltip, masked = node_json(QUERY, "sizeText, detailText", expression)
    assert "ui.shapes.size.polygon" not in row and "ui.shapes.size.polygon" in tooltip
    assert "ui.shapes.size.polygon" not in masked  # a mask has no points
    build = read_static("js", "components", "boxes", "box-build.js")
    assert "detailOf: (box) => (s.editor.detailText ?? s.editor.sizeText)(box)," in build
