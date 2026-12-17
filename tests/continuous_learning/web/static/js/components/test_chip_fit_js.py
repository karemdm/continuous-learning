from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "chip-fit.js")

SETUP = """
const surface = document.createElement("div");
surface.rect = { left: 0, top: 0, right: 200, bottom: 100, width: 200, height: 100 };
const chip = (right, cls = "box-chip") => {
  const node = document.createElement("span");
  node.className = cls;
  node.rect = { left: right - 30, top: 0, right, bottom: 10, width: 30, height: 10 };
  surface.append(node);
  return node;
};
"""


@needs_node
def test_a_chip_that_ends_past_the_right_edge_is_flipped_and_the_others_are_not():
    script = (
        SETUP
        + """
    const inside = chip(150);
    const outside = chip(230);
    mod.keepChipsInside(surface, ".box-chip");
    return [inside.classList.contains("is-flip"), outside.classList.contains("is-flip")];
    """
    )
    assert dom_run(MODULE, script) == [False, True]


@needs_node
def test_half_a_pixel_of_overhang_is_tolerated():
    script = (
        SETUP
        + """
    const edge = chip(200.5);
    const over = chip(200.6);
    mod.keepChipsInside(surface, ".box-chip");
    return [edge.classList.contains("is-flip"), over.classList.contains("is-flip")];
    """
    )
    assert dom_run(MODULE, script) == [False, True]


@needs_node
def test_a_chip_that_fits_again_loses_its_flip():
    script = (
        SETUP
        + """
    const node = chip(230);
    mod.keepChipsInside(surface, ".box-chip");
    const flipped = node.classList.contains("is-flip");
    node.rect = { left: 100, top: 0, right: 130, bottom: 10, width: 30, height: 10 };
    mod.keepChipsInside(surface, ".box-chip");
    return [flipped, node.classList.contains("is-flip")];
    """
    )
    assert dom_run(MODULE, script) == [True, False]


@needs_node
def test_only_the_chips_the_selector_names_are_touched():
    script = (
        SETUP
        + """
    const named = chip(230, "box-chip");
    const other = chip(230, "tag-chip");
    mod.keepChipsInside(surface, ".box-chip");
    return [named.classList.contains("is-flip"), other.classList.contains("is-flip")];
    """
    )
    assert dom_run(MODULE, script) == [True, False]


@needs_node
def test_a_surface_with_no_width_is_left_as_it_is():
    script = (
        SETUP
        + """
    surface.rect = { left: 0, top: 0, right: 0, bottom: 0, width: 0, height: 0 };
    const node = chip(230);
    node.classList.add("is-flip");
    mod.keepChipsInside(surface, ".box-chip");
    return node.classList.contains("is-flip");
    """
    )
    assert dom_run(MODULE, script) is True
