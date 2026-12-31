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
def test_a_chip_wider_than_the_room_on_both_sides_starts_at_the_left_edge_and_loses_the_shift_when_it_fits():
    script = (
        SETUP
        + """
    const wide = chip(230);
    wide.rect = { left: 40, top: 0, right: 230, bottom: 10, width: 190, height: 10 };
    const flipped = { left: -40, top: 0, right: 150, bottom: 10, width: 190, height: 10 };
    wide.getBoundingClientRect = () => (wide.classList.contains("is-flip") ? flipped : wide.rect);
    mod.keepChipsInside(surface, ".box-chip");
    const shifted = [wide.classList.contains("is-flip"), wide.style.getPropertyValue("--chip-shift")];
    wide.rect = { left: 10, top: 0, right: 40, bottom: 10, width: 30, height: 10 };
    mod.keepChipsInside(surface, ".box-chip");
    return [shifted, wide.style.getPropertyValue("--chip-shift")];
    """
    )
    assert dom_run(MODULE, script) == [[False, "-40px"], ""]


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


@needs_node
def test_a_chip_that_covers_one_already_shown_folds_into_a_tick_and_one_apart_does_not():
    script = (
        SETUP
        + """
    const first = chip(60);
    const over = chip(80);
    const apart = chip(150);
    mod.tickCrowdedChips([first, over, apart]);
    return [first, over, apart].map((node) => node.classList.contains("is-tick"));
    """
    )
    assert dom_run(MODULE, script) == [False, True, False]


@needs_node
def test_the_chip_of_a_selected_or_hovered_shape_is_never_folded_and_wins_the_place():
    script = (
        SETUP
        + """
    const first = chip(60);
    const shape = document.createElement("div");
    shape.className = "box-shape is-hovered";
    surface.append(shape);
    const pinned = chip(80);
    shape.append(pinned);
    mod.tickCrowdedChips([first, pinned]);
    return [first.classList.contains("is-tick"), pinned.classList.contains("is-tick")];
    """
    )
    assert dom_run(MODULE, script) == [True, False]


@needs_node
def test_a_tick_unfolds_when_its_chip_has_room_again():
    script = (
        SETUP
        + """
    const first = chip(60);
    const over = chip(80);
    mod.tickCrowdedChips([first, over]);
    const folded = over.classList.contains("is-tick");
    over.rect = { left: 120, top: 0, right: 150, bottom: 10, width: 30, height: 10 };
    mod.fitChips(surface, ".box-chip");
    return [folded, over.classList.contains("is-tick")];
    """
    )
    assert dom_run(MODULE, script) == [True, False]


@needs_node
def test_in_a_selected_group_a_chip_that_covers_another_selected_one_folds():
    script = (
        SETUP
        + """
    const inGroup = (right) => {
      const shape = document.createElement("div");
      shape.className = "box-shape is-selected";
      surface.append(shape);
      const node = chip(right);
      shape.append(node);
      return node;
    };
    const first = inGroup(60);
    const over = inGroup(80);
    mod.tickCrowdedChips([first, over]);
    return [first.classList.contains("is-tick"), over.classList.contains("is-tick")];
    """
    )
    assert dom_run(MODULE, script) == [False, True]
