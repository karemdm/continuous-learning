from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "shapes", "review-pointer.js")

SETUP = """
const log = { rendered: [], picks: [], hovers: [], said: [], outer: [] };
const shape = { render: (s) => log.rendered.push(s.selectedId), describe: (s, item) => `d ${item.id}` };
const it = (id, bbox, extra = {}) => ({ id, bbox, level: "likely", area: bbox[2] * bbox[3], ...extra });
const wrapper = document.createElement("div");
wrapper.addEventListener("pointerdown", (event) => log.outer.push(event.type));
wrapper.addEventListener("dblclick", (event) => log.outer.push(event.type));
const make = (items, over = {}) => {
  const surface = document.createElement("div");
  surface.rect = { left: 0, top: 0, right: 100, bottom: 100, width: 100, height: 100 };
  wrapper.append(surface);
  const s = { shape, items, surface, edits: new Map(), hiddenIds: new Set(),
    found: { provides_scores: false },
    threshold: 0, levels: new Set(["likely", "uncertain"]), selectedId: null, hoverId: null, editing: false,
    announce: (text) => log.said.push(text), onPick: (id) => log.picks.push(id),
    onHover: (id) => log.hovers.push(id), ...over };
  for (const item of items) {
    const box = document.createElement("div");
    box.setAttribute("data-sg", item.id);
    surface.append(box);
  }
  return s;
};
const boxOf = (s, id) => s.surface.children.find((n) => n.dataset.sg === id);
const fire = (target, type, x, y, extra = {}) => {
  const event = Object.assign(new Event(type, { bubbles: true, cancelable: true }),
    { button: 0, clientX: x, clientY: y, pointerType: "mouse", isPrimary: true }, extra);
  target.dispatchEvent(event);
  return event;
};
"""


@needs_node
def test_held_at_gives_the_suggestions_whose_box_holds_the_point_smallest_first():
    found = dom_run(
        MODULE,
        SETUP
        + """
const s = make([it("big", [0, 0, 1, 1]), it("small", [0.2, 0.2, 0.2, 0.2]), it("far", [0.7, 0.7, 0.2, 0.2])]);
return [mod.heldAt(s, { x: 0.3, y: 0.3 }), mod.heldAt(s, { x: 0.8, y: 0.8 }), mod.heldAt(s, { x: 2, y: 2 })];
""",
    )
    assert found == [["small", "big"], ["far", "big"], []]


@needs_node
def test_held_at_orders_by_the_area_of_the_suggestion_when_it_is_given():
    found = dom_run(
        MODULE,
        SETUP
        + """
const s = make([it("wide", [0, 0, 1, 1], { area: 10 }), it("tight", [0.2, 0.2, 0.5, 0.5], { area: 90 }),
  it("tiny", [0.3, 0.3, 0.1, 0.1], { area: 50 })]);
return mod.heldAt(s, { x: 0.35, y: 0.35 });
""",
    )
    assert found == ["wide", "tiny", "tight"]


@needs_node
def test_held_at_follows_the_pixels_once_they_are_read_and_the_box_until_then():
    found = dom_run(
        MODULE,
        SETUP
        + """
const set = Uint8Array.of(1, 0, 0, 1);
const s = make([it("read", [0, 0, 1, 1], { set, setSize: { width: 2, height: 2 } }), it("waiting", [0, 0,
  1, 1])]);
return [mod.heldAt(s, { x: 0.25, y: 0.25 }), mod.heldAt(s, { x: 0.75, y: 0.25 }),
  mod.heldAt(s, { x: 1, y: 1 })];
""",
    )
    assert found == [["read", "waiting"], ["waiting"], ["read", "waiting"]]


@needs_node
def test_held_at_skips_suggestions_on_their_way_hidden_or_under_the_threshold():
    found = dom_run(
        MODULE,
        SETUP
        + """
const s = make([it("a", [0, 0, 1, 1], { score: 0.9 }), it("b", [0, 0, 1, 1], { pending: true, score: 0.9 }),
  it("c", [0, 0, 1, 1], { score: 0.9 }), it("d", [0, 0, 1, 1], { score: 0.1 })],
  { found: { provides_scores: true }, threshold: 0.5 });
s.hiddenIds.add("c");
return mod.heldAt(s, { x: 0.5, y: 0.5 });
""",
    )
    assert found == ["a"]


@needs_node
def test_pressing_a_suggestion_selects_it_announces_it_and_keeps_the_press_from_panning():
    found = dom_run(
        MODULE,
        SETUP
        + """
const s = make([it("big", [0, 0, 1, 1]), it("small", [0.2, 0.2, 0.2, 0.2])]);
mod.listenReview(s);
fire(boxOf(s, "small"), "pointerdown", 30, 30);
return [s.selectedId, log.picks, log.said, log.rendered, log.outer];
""",
    )
    assert found == ["small", ["small"], ["d small"], ["small"], []]


@needs_node
def test_pressing_the_selected_suggestion_again_goes_to_the_next_one_under_the_pointer():
    found = dom_run(
        MODULE,
        SETUP
        + """
const s = make([it("big", [0, 0, 1, 1]), it("small", [0.2, 0.2, 0.2, 0.2])], { selectedId: "small" });
mod.listenReview(s);
fire(boxOf(s, "small"), "pointerdown", 30, 30);
const first = s.selectedId;
fire(boxOf(s, "big"), "pointerdown", 30, 30);
return [first, s.selectedId, log.picks];
""",
    )
    assert found == ["big", "small", ["big", "small"]]


@needs_node
def test_pressing_a_suggestion_that_was_changed_goes_back_to_its_correct_state():
    found = dom_run(
        MODULE,
        SETUP
        + """
const s = make([it("a", [0, 0, 1, 1])]);
s.edits.set("a", "c2");
mod.listenReview(s);
fire(boxOf(s, "a"), "pointerdown", 50, 50);
return [s.selectedId, s.editing];
""",
    )
    assert found == ["a", True]


@needs_node
def test_a_press_that_is_not_a_plain_primary_press_on_a_suggestion_is_left_alone():
    found = dom_run(
        MODULE,
        SETUP
        + """
const s = make([it("a", [0, 0, 1, 1]), it("busy", [0, 0, 0.2, 0.2], { pending: true })]);
mod.listenReview(s);
fire(boxOf(s, "a"), "pointerdown", 50, 50, { button: 2 });
fire(boxOf(s, "a"), "pointerdown", 50, 50, { pointerType: "touch", isPrimary: false });
fire(s.surface, "pointerdown", 50, 50);
const alone = make([it("busy", [0, 0, 1, 1], { pending: true })]);
mod.listenReview(alone);
fire(boxOf(alone, "busy"), "pointerdown", 10, 10);
return [s.selectedId, log.picks, log.rendered, log.outer.length, alone.selectedId];
""",
    )
    assert found == [None, [], [], 4, None]


@needs_node
def test_a_touch_press_with_the_primary_finger_selects():
    found = dom_run(
        MODULE,
        SETUP
        + """
const s = make([it("a", [0, 0, 1, 1])]);
mod.listenReview(s);
fire(boxOf(s, "a"), "pointerdown", 50, 50, { pointerType: "touch", isPrimary: true });
return s.selectedId;
""",
    )
    assert found == "a"


@needs_node
def test_moving_over_a_suggestion_highlights_it_and_tells_the_screen_once():
    found = dom_run(
        MODULE,
        SETUP
        + """
const s = make([it("big", [0, 0, 1, 1]), it("small", [0.2, 0.2, 0.2, 0.2])]);
mod.listenReview(s);
fire(boxOf(s, "small"), "pointermove", 30, 30);
fire(boxOf(s, "small"), "pointermove", 31, 31);
const first = [s.hoverId, boxOf(s, "small").classList.contains("is-hovered")];
fire(boxOf(s, "big"), "pointermove", 90, 90);
return [first, s.hoverId, boxOf(s, "small").classList.contains("is-hovered"),
  boxOf(s, "big").classList.contains("is-hovered"), log.hovers];
""",
    )
    assert found == [["small", True], "big", False, True, ["small", "big"]]


@needs_node
def test_hover_keeps_the_selected_suggestion_when_the_pointer_is_inside_it():
    found = dom_run(
        MODULE,
        SETUP
        + """
const s = make([it("big", [0, 0, 1, 1]), it("small", [0.2, 0.2, 0.2, 0.2])], { selectedId: "big" });
mod.listenReview(s);
fire(boxOf(s, "small"), "pointermove", 30, 30);
return s.hoverId;
""",
    )
    assert found == "big"


@needs_node
def test_moving_off_every_suggestion_or_with_a_finger_does_not_highlight():
    found = dom_run(
        MODULE,
        SETUP
        + """
const s = make([it("a", [0, 0, 0.2, 0.2])]);
mod.listenReview(s);
fire(boxOf(s, "a"), "pointermove", 10, 10, { pointerType: "touch" });
const touch = s.hoverId;
fire(boxOf(s, "a"), "pointermove", 10, 10);
fire(s.surface, "pointermove", 90, 90);
return [touch, s.hoverId, log.hovers];
""",
    )
    assert found == [None, None, ["a", None]]


@needs_node
def test_leaving_the_surface_clears_the_highlight_once():
    found = dom_run(
        MODULE,
        SETUP
        + """
const s = make([it("a", [0, 0, 1, 1])]);
mod.listenReview(s);
fire(s.surface, "pointerleave", 0, 0);
const idle = log.hovers.length;
fire(boxOf(s, "a"), "pointermove", 10, 10);
fire(s.surface, "pointerleave", 0, 0);
fire(s.surface, "pointerleave", 0, 0);
return [idle, log.hovers, s.hoverId, boxOf(s, "a").classList.contains("is-hovered")];
""",
    )
    assert found == [0, ["a", None], None, False]


@needs_node
def test_a_double_click_on_the_surface_does_not_reach_the_canvas():
    found = dom_run(
        MODULE,
        SETUP
        + """
const s = make([it("a", [0, 0, 1, 1])]);
mod.listenReview(s);
fire(boxOf(s, "a"), "dblclick", 50, 50);
return log.outer;
""",
    )
    assert found == []
