from tests.continuous_learning.web.page_helpers import needs_node, node_json


@needs_node
def test_the_side_panel_width_stays_between_240_and_520_pixels():
    expression = "[clampWidth(100), clampWidth(300.4), clampWidth(900), clampWidth(NaN), SIDE_WIDTH.default]"
    widths = node_json(("components", "label", "label-splitter.js"), "clampWidth, SIDE_WIDTH", expression)
    assert widths == [240, 300, 520, 280, 280]
