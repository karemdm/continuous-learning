from tests.continuous_learning.web.page_helpers import needs_node, node_json


@needs_node
def test_the_side_panel_width_stays_between_240_and_520_pixels():
    expression = "[clampWidth(100), clampWidth(300.4), clampWidth(900), clampWidth(NaN), SIDE_WIDTH.default]"
    widths = node_json(("components", "label", "label-splitter.js"), "clampWidth, SIDE_WIDTH", expression)
    assert widths == [240, 300, 520, 280, 280]


@needs_node
def test_a_panel_nobody_resized_takes_a_share_of_a_wide_window():
    expression = "[1024, 1600, 1920, 3840, NaN].map((width) => defaultWidth(width))"
    widths = node_json(("components", "label", "label-splitter.js"), "defaultWidth", expression)
    assert widths == [280, 288, 346, 360, 280]
