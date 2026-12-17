from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "float.js")

SETUP = """
const panel = document.createElement("div");
panel.rect = { left: 0, top: 0, right: 100, bottom: 50, width: 100, height: 50 };
const button = document.createElement("button");
const put = (left, top, width = 40, height = 20) => {
  button.rect = { left, top, right: left + width, bottom: top + height, width, height };
};
"""


@needs_node
def test_a_panel_with_room_opens_below_its_button_aligned_to_its_left_edge():
    script = (
        SETUP
        + """
    put(300, 100);
    mod.placeFloating(panel, button);
    const s = panel.style;
    return [s.position, s.insetInlineStart, s.insetBlockStart, s.insetBlockEnd, s.maxInlineSize];
    """
    )
    assert dom_run(MODULE, script) == ["fixed", "300px", "124px", "auto", "1264px"]


@needs_node
def test_a_panel_near_the_right_edge_is_pulled_back_inside_the_window():
    script = (
        SETUP
        + """
    put(1250, 100);
    mod.placeFloating(panel, button);
    return panel.style.insetInlineStart;
    """
    )
    assert dom_run(MODULE, script) == "1172px"


@needs_node
def test_a_panel_left_of_the_window_is_kept_eight_pixels_from_the_edge():
    script = (
        SETUP
        + """
    put(-30, 100);
    mod.placeFloating(panel, button);
    return panel.style.insetInlineStart;
    """
    )
    assert dom_run(MODULE, script) == "8px"


@needs_node
def test_a_panel_without_room_below_opens_above_the_button():
    script = (
        SETUP
        + """
    put(300, 760, 40, 20);
    mod.placeFloating(panel, button);
    const s = panel.style;
    return [s.insetBlockStart, s.insetBlockEnd];
    """
    )
    assert dom_run(MODULE, script) == ["auto", "44px"]


@needs_node
def test_unplacing_clears_every_property_the_placement_set():
    script = (
        SETUP
        + """
    put(300, 100);
    mod.placeFloating(panel, button);
    mod.unplaceFloating(panel);
    const s = panel.style;
    return ["position", "maxInlineSize", "insetInlineStart", "insetInlineEnd", "insetBlockStart",
      "insetBlockEnd"]
      .map((name) => s[name]);
    """
    )
    assert dom_run(MODULE, script) == [""] * 6
