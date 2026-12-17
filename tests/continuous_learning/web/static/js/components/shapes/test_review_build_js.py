from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "shapes", "review-build.js")

SETUP = """
const ctx = {
  createImageData: (w, h) => ({ data: new Uint8ClampedArray(w * h * 4) }),
  putImageData() {},
};
Element.prototype.getContext = () => ctx;
const names = { c1: { id: "c1", name: "Snow", color: "#ff0000" }, c2: { id: "c2", name: "Rock",
  color: "#0000ff" } };
const shape = { classIdOf: (s, item) => s.edits.get(item.id) ?? item.class_id, describe: (s,
  item) => `d ${item.id}` };
const item = (over = {}) => ({ id: "a", bbox: [0, 0, 1, 1], class_id: "c1", level: "likely", kind: "mask",
  set: new Uint8Array(8), setSize: { width: 4, height: 2 }, ...over });
let changes = 0;
const make = (items, over = {}) => ({
  host: document.createElement("div"), projectId: "p1", type: "masks", shape, items, edits: new Map(),
  hiddenIds: new Set(), isolatedClass: null, hoverId: null, selectedId: "a", editing: true,
  found: { provides_scores: false }, threshold: 0, levels: new Set(["likely", "uncertain"]),
  size: { width: 4, height: 2 }, classOf: (id) => names[id] ?? null, onChange: () => { changes += 1; },
    ...over,
});
const down = (el, type, x, y, extra = {}) => el.dispatchEvent(Object.assign(
  new Event(type, { bubbles: true, cancelable: true }),
  { button: 0, clientX: x, clientY: y, pointerId: 1, pointerType: "mouse", isPrimary: true }, extra));
const painted = (item) => item.set.some((value) => value === 1);
"""


@needs_node
def test_building_a_review_gives_it_its_route_reader_and_an_empty_surface_inside_the_host():
    found = dom_run(
        MODULE,
        SETUP
        + """
const s = make([]);
mod.buildReview(s);
return [s.base, s.surface.className, s.host.children[0] === s.surface, s.surface.children.length,
  typeof s.reader.load, typeof s.reader.forget, typeof s.fix.setTool];
""",
    )
    assert found == [
        "/api/projects/p1/types/masks",
        "sg-surface",
        True,
        0,
        "function",
        "function",
        "function",
    ]


@needs_node
def test_the_route_of_the_review_follows_its_project_and_type():
    found = dom_run(
        MODULE,
        SETUP
        + """
const s = make([], { projectId: "p9", type: "anomaly detection" });
mod.buildReview(s);
return s.base;
""",
    )
    assert found == "/api/projects/p9/types/anomaly%20detection"


@needs_node
def test_a_stroke_of_the_brush_paints_the_selected_suggestion_and_keeps_its_class_as_an_edit():
    found = dom_run(
        MODULE,
        SETUP
        + """
const mask = item();
const s = make([mask]);
mod.buildReview(s);
down(s.fix.element, "pointerdown", 50, 50);
down(s.fix.element, "pointerup", 50, 50);
return [painted(mask), [...s.edits], mask.fillKey, changes];
""",
    )
    assert found == [True, [["a", "c1"]], None, 1]


@needs_node
def test_the_class_the_person_already_chose_is_kept_when_the_pixels_change():
    found = dom_run(
        MODULE,
        SETUP
        + """
const mask = item();
const s = make([mask]);
s.edits.set("a", "c2");
mod.buildReview(s);
down(s.fix.element, "pointerdown", 50, 50);
down(s.fix.element, "pointerup", 50, 50);
return [...s.edits];
""",
    )
    assert found == [["a", "c2"]]


@needs_node
def test_the_fill_is_drawn_again_with_the_new_pixels_after_a_stroke():
    found = dom_run(
        MODULE,
        SETUP
        + """
const mask = item({ picture: {}, fillKey: "stale" });
const s = make([mask]);
mod.buildReview(s);
down(s.fix.element, "pointerdown", 50, 50);
down(s.fix.element, "pointerup", 50, 50);
return [mask.fillKey, mask.fill.tagName, s.surface.children[0] === mask.fill];
""",
    )
    assert found == ["#ff0000|true", "CANVAS", True]


@needs_node
def test_while_a_stroke_goes_on_only_the_fill_is_refreshed_and_the_surface_is_drawn_when_it_ends():
    found = dom_run(
        MODULE,
        SETUP
        + """
const mask = item({ picture: {} });
const s = make([mask]);
mod.buildReview(s);
down(s.fix.element, "pointerdown", 20, 20);
down(s.fix.element, "pointermove", 80, 80);
await tick();
const during = [changes, Boolean(mask.fill), s.edits.size];
down(s.fix.element, "pointerup", 80, 80);
return [during, changes];
""",
    )
    assert found == [[0, True, 1], 1]


@needs_node
def test_the_brush_does_nothing_when_nothing_is_being_corrected():
    found = dom_run(
        MODULE,
        SETUP
        + """
const idle = item();
const s = make([idle], { editing: false });
mod.buildReview(s);
down(s.fix.element, "pointerdown", 50, 50);
const off = painted(idle);
s.editing = true;
idle.pending = true;
down(s.fix.element, "pointerdown", 50, 50);
const pending = painted(idle);
idle.pending = false;
idle.set = null;
down(s.fix.element, "pointerdown", 50, 50);
s.selectedId = "other";
idle.set = new Uint8Array(8);
down(s.fix.element, "pointerdown", 50, 50);
return [off, pending, painted(idle), s.edits.size];
""",
    )
    assert found == [False, False, False, 0]


@needs_node
def test_changing_the_brush_tool_draws_the_review_again():
    found = dom_run(
        MODULE,
        SETUP
        + """
const s = make([item()]);
mod.buildReview(s);
s.fix.setTool("eraser");
const once = [changes, s.fix.tool()];
s.fix.setTool("eraser");
return [once, changes];
""",
    )
    assert found == [[1, "eraser"], 1]
