import re

from tests.continuous_learning.web.page_helpers import read_label_screen, read_static


def test_the_tool_rail_lists_only_tools_that_exist_and_the_tabs_only_panels_that_exist():
    tools = read_static("js", "components", "label-tools.js")
    assert re.search(r"export const TOOLS = \{\s*classification: \[\{", tools)
    # classification has one tool, detection Select, Box and Pan,
    # segmentation Select, Polygon, Brush, Eraser, Click-to-segment and Pan
    assert tools.count('{ id: "') == 10
    assert re.findall(r'\{ id: "([a-z]+)", icon', tools) == [
        "select",
        "polygon",
        "brush",
        "eraser",
        "segment",
        "pan",
        "classify",
        "select",
        "box",
        "pan",
    ]
    assert "segmentation: SHAPE_TOOLS" in tools and "instance_segmentation" not in tools
    screen = read_label_screen()
    ids = re.findall(r'\{ id: "([a-z]+)", label: "ui\.label\.(?:classes|tab\.[a-z]+)"', screen)
    assert ids == ["classes", "info"]
