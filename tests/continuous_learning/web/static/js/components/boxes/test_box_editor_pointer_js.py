# ruff: noqa: E501 (lines of JavaScript)
import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import STATIC_DIR, needs_node

MODULE = ("components", "boxes", "box-editor-pointer.js")
BOXES_DIR = STATIC_DIR.joinpath("js", "components", "boxes")
STATE_URL = json.dumps(BOXES_DIR.joinpath("box-editor-state.js").as_uri())
API_URL = json.dumps(BOXES_DIR.joinpath("box-editor-api.js").as_uri())

SETUP = (
    f"const STATE_URL = {STATE_URL};\nconst API_URL = {API_URL};\n"
    + """
globalThis.CSS = { escape: (text) => text };
const { createEditorState } = await import(STATE_URL);
const { EDITOR_API } = await import(API_URL);
const log = { commits: [], selects: [], hovers: [], picked: [] };
const make = (boxes = [], tool = "select") => {
  const s = createEditorState({
    host: document.createElement("div"),
    onCommit: (next, kind) => log.commits.push({ kind, boxes: next }),
    onSelect: (id) => log.selects.push(id),
    onHover: (id) => log.hovers.push(id),
    currentClass: () => ({ id: "c1", color: "#ff0000" }),
    classOf: () => ({ id: "c1", name: "cat", color: "#ff0000" }),
    digitOf: () => null,
    suggestionAt: () => false,
    pickSuggestion: (at) => log.picked.push(at),
  });
  s.surface.rect = { left: 0, top: 0, right: 200, bottom: 200, width: 200, height: 200 };
  EDITOR_API.setImage(s, 200, 200);
  EDITOR_API.setBoxes(s, boxes);
  EDITOR_API.setTool(s, tool);
  mod.wirePointer(s);
  return s;
};
const ev = (type, x, y, extra = {}) => Object.assign(
  new Event(type, { bubbles: true, cancelable: true }),
  { button: 0, clientX: x, clientY: y, pointerId: 1, pointerType: "mouse", isPrimary: true },
  extra,
);
const CAT = { id: "b1", class_id: "c1", bbox: [0.1, 0.1, 0.4, 0.4], source: "human" };
const round = (bbox) => bbox.map((v) => Math.round(v * 1000) / 1000);
const shape = (s, id) => s.shapes.querySelector(`[data-box="${id}"]`);
"""
)


@needs_node
def test_dragging_with_the_box_tool_draws_a_box_and_commits_it_selected():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const s = make([], "box");
        s.surface.dispatchEvent(ev("pointerdown", 20, 20));
        s.surface.dispatchEvent(ev("pointermove", 120, 80));
        const live = { draft: !s.draft.hidden, width: s.draft.style.width, readout: !s.readout.hidden };
        s.surface.dispatchEvent(ev("pointerup", 120, 80));
        return {
          live,
          done: { draft: s.draft.hidden, readout: s.readout.hidden, gesture: s.gesture },
          commits: log.commits.map((c) => [c.kind, c.boxes.length, round(c.boxes[0].bbox),
            c.boxes[0].class_id]),
          selects: log.selects.length,
          drawn: s.shapes.children.length,
        };
        """,
    )
    assert shown["live"] == {"draft": True, "width": "50%", "readout": True}
    assert shown["done"] == {"draft": True, "readout": True, "gesture": None}
    assert shown["commits"] == [["add", 1, [0.1, 0.1, 0.5, 0.3], "c1"]]
    assert shown["selects"] == 1
    assert shown["drawn"] == 1


@needs_node
def test_two_clicks_with_the_box_tool_draw_a_box_from_the_first_corner():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const s = make([], "box");
        s.surface.dispatchEvent(ev("pointerdown", 40, 40));
        s.surface.dispatchEvent(ev("pointerup", 40, 40));
        const corner = { marker: !s.marker.hidden, left: s.marker.style.left, saved: log.commits.length };
        s.surface.dispatchEvent(ev("pointerdown", 100, 120));
        s.surface.dispatchEvent(ev("pointerup", 100, 120));
        return {
          corner,
          marker: !s.marker.hidden,
          commits: log.commits.map((c) => [c.kind, round(c.boxes[0].bbox)]),
        };
        """,
    )
    assert shown["corner"] == {"marker": True, "left": "20%", "saved": 0}
    assert shown["marker"] is False
    assert shown["commits"] == [["add", [0.2, 0.2, 0.3, 0.4]]]


@needs_node
def test_dragging_a_box_with_the_select_tool_moves_it_and_keeps_it_inside_the_image():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const s = make([CAT]);
        shape(s, "b1").dispatchEvent(ev("pointerdown", 30, 30));
        s.surface.dispatchEvent(ev("pointermove", 50, 40));
        const during = Math.round(parseFloat(shape(s, "b1").style.left));
        s.surface.dispatchEvent(ev("pointermove", 500, 40));
        const clamped = Math.round(parseFloat(shape(s, "b1").style.left));
        s.surface.dispatchEvent(ev("pointerup", 500, 40));
        return {
          during,
          clamped,
          selected: s.selectedId,
          commits: log.commits.map((c) => [c.kind, round(c.boxes[0].bbox)]),
        };
        """,
    )
    assert shown["during"] == 20
    assert shown["clamped"] == 60
    assert shown["selected"] == "b1"
    assert shown["commits"] == [["move", [0.6, 0.15, 0.4, 0.4]]]


@needs_node
def test_a_press_that_does_not_move_selects_the_box_without_changing_it():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const s = make([CAT]);
        shape(s, "b1").dispatchEvent(ev("pointerdown", 30, 30));
        s.surface.dispatchEvent(ev("pointerup", 30, 30));
        const selected = s.selectedId;
        s.surface.dispatchEvent(ev("pointerdown", 190, 190));
        return { selected, after: s.selectedId, commits: log.commits.length, selects: log.selects };
        """,
    )
    assert shown == {"selected": "b1", "after": None, "commits": 0, "selects": ["b1", None]}


@needs_node
def test_dragging_a_handle_of_the_selected_box_resizes_it():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const s = make([CAT]);
        EDITOR_API.select(s, "b1");
        const handle = shape(s, "b1").querySelector('[data-handle="se"]');
        handle.dispatchEvent(ev("pointerdown", 100, 100));
        s.surface.dispatchEvent(ev("pointermove", 120, 130));
        const readout = !s.readout.hidden;
        s.surface.dispatchEvent(ev("pointerup", 120, 130));
        return { readout, commits: log.commits.map((c) => [c.kind, round(c.boxes[0].bbox)]) };
        """,
    )
    assert shown["readout"] is True
    assert shown["commits"] == [["resize", [0.1, 0.1, 0.5, 0.55]]]


@needs_node
def test_hovering_a_box_tells_the_screen_and_leaving_the_layer_clears_it():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const s = make([CAT]);
        shape(s, "b1").dispatchEvent(ev("pointermove", 30, 30));
        const hovered = [s.hoverId, shape(s, "b1").classList.contains("is-hovered")];
        s.surface.dispatchEvent(ev("pointerleave", 0, 0));
        return { hovered, after: s.hoverId, hovers: log.hovers };
        """,
    )
    assert shown == {"hovered": ["b1", True], "after": None, "hovers": ["b1", None]}


@needs_node
def test_a_second_finger_cancels_the_stroke_and_the_pan_tool_draws_nothing():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const s = make([CAT]);
        const touch = { pointerType: "touch" };
        shape(s, "b1").dispatchEvent(ev("pointerdown", 30, 30, { ...touch, pointerId: 1 }));
        const started = s.gesture?.kind;
        s.surface.dispatchEvent(ev("pointerdown", 80, 80, { ...touch, pointerId: 2, isPrimary: false }));
        const dropped = [s.gesture, s.fingers.size];
        s.surface.dispatchEvent(ev("pointerup", 80, 80, { ...touch, pointerId: 2 }));
        const pan = make([], "pan");
        pan.surface.dispatchEvent(ev("pointerdown", 20, 20));
        return { started, dropped, pan: pan.gesture, commits: log.commits.length };
        """,
    )
    assert shown == {"started": "move", "dropped": [None, 2], "pan": None, "commits": 0}


@needs_node
def test_a_double_click_does_not_reach_the_canvas_while_the_box_tool_is_on():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const reached = [];
        const host = document.createElement("div");
        const drawing = make([], "box");
        const selecting = make([], "select");
        for (const s of [drawing, selecting]) {
          host.append(s.surface);
          s.surface.dispatchEvent(new Event("dblclick", { bubbles: true }));
        }
        host.addEventListener("dblclick", () => reached.push("host"));
        drawing.surface.dispatchEvent(new Event("dblclick", { bubbles: true }));
        selecting.surface.dispatchEvent(new Event("dblclick", { bubbles: true }));
        return reached;
        """,
    )
    assert shown == ["host"]


@needs_node
def test_moving_the_hover_redraws_only_the_two_boxes_that_changed_and_dims_the_rest():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const boxes = ["b1", "b2", "b3"].map((id, n) => (
          { ...CAT, id, bbox: [0.1 + 0.3 * n, 0.1, 0.2, 0.2] }));
        const s = make(boxes);
        const far = shape(s, "b3");
        far.kept = true;
        const state = () => ["b1", "b2", "b3"].map((id) => {
          const node = shape(s, id);
          const flags = node.classList;
          return [node.kept === true, flags.contains("is-hovered"), flags.contains("is-dimmed")];
        });
        shape(s, "b1").dispatchEvent(ev("pointermove", 30, 30));
        const first = state();
        shape(s, "b2").dispatchEvent(ev("pointermove", 90, 30));
        const second = state();
        s.surface.dispatchEvent(ev("pointerleave", 0, 0));
        return { first, second, last: state() };
        """,
    )
    assert shown["first"] == [[False, True, False], [False, False, True], [True, False, True]]
    assert shown["second"] == [[False, False, True], [False, True, False], [True, False, True]]
    assert shown["last"] == [[False, False, False], [False, False, False], [True, False, False]]


TWO = """
const DOG = { id: "b2", class_id: "c1", bbox: [0.6, 0.6, 0.2, 0.2], source: "human" };
const picked = (s) => s.shapes.querySelectorAll(".box-shape.is-selected").map((node) => node.dataset.box).sort();
"""


@needs_node
def test_shift_or_ctrl_and_a_click_add_a_box_to_the_selection_or_take_it_out_with_either_tool():
    shown = dom_run(
        MODULE,
        SETUP
        + TWO
        + """
        const s = make([CAT, DOG]);
        shape(s, "b1").dispatchEvent(ev("pointerdown", 30, 30));
        s.surface.dispatchEvent(ev("pointerup", 30, 30));
        shape(s, "b2").dispatchEvent(ev("pointerdown", 140, 140, { shiftKey: true }));
        s.surface.dispatchEvent(ev("pointerup", 140, 140, { shiftKey: true }));
        const both = { picked: picked(s), handles: s.shapes.querySelectorAll(".box-handle").length, last: log.selects.at(-1) };
        shape(s, "b1").dispatchEvent(ev("pointerdown", 30, 30, { ctrlKey: true }));
        s.surface.dispatchEvent(ev("pointerup", 30, 30, { ctrlKey: true }));
        const one = { picked: picked(s), selected: s.selectedId };
        s.surface.dispatchEvent(ev("pointerdown", 190, 10, { shiftKey: true }));
        const kept = picked(s);
        EDITOR_API.setTool(s, "box");
        s.surface.dispatchEvent(ev("pointerdown", 30, 30, { shiftKey: true }));
        s.surface.dispatchEvent(ev("pointerup", 30, 30, { shiftKey: true }));
        return { both, one, kept, box: picked(s), commits: log.commits.length };
        """,
    )
    # several selected show no handle: a handle would seem to resize them all
    assert shown["both"] == {"picked": ["b1", "b2"], "handles": 0, "last": None}
    assert shown["one"] == {"picked": ["b2"], "selected": "b2"}
    assert shown["kept"] == ["b2"]  # Shift on empty space keeps the selection
    assert shown["box"] == ["b1", "b2"]
    assert shown["commits"] == 0


@needs_node
def test_dragging_one_of_several_selected_boxes_moves_them_all_as_one_change_stopping_at_the_edge():
    shown = dom_run(
        MODULE,
        SETUP
        + TWO
        + """
        const s = make([CAT, DOG]);
        EDITOR_API.selectAll(s);
        shape(s, "b1").dispatchEvent(ev("pointerdown", 30, 30));
        s.surface.dispatchEvent(ev("pointermove", 500, 30));
        const live = [shape(s, "b1").style.left, shape(s, "b2").style.left];
        s.surface.dispatchEvent(ev("pointerup", 500, 30));
        return {
          live,
          commits: log.commits.map((c) => [c.kind, c.boxes.map((box) => round(box.bbox))]),
          picked: picked(s),
        };
        """,
    )
    # the box on the right stops at the edge, and the other one keeps its distance
    assert [round(float(v.rstrip("%"))) for v in shown["live"]] == [30, 80]
    assert shown["commits"] == [["move", [[0.3, 0.1, 0.4, 0.4], [0.8, 0.6, 0.2, 0.2]]]]
    assert shown["picked"] == ["b1", "b2"]


@needs_node
def test_a_click_on_one_of_several_selected_boxes_keeps_that_one_alone():
    shown = dom_run(
        MODULE,
        SETUP
        + TWO
        + """
        const s = make([CAT, DOG]);
        EDITOR_API.selectAll(s);
        shape(s, "b2").dispatchEvent(ev("pointerdown", 140, 140));
        s.surface.dispatchEvent(ev("pointerup", 140, 140));
        return { picked: picked(s), handles: s.shapes.querySelectorAll(".box-handle").length, commits: log.commits.length };
        """,
    )
    # the box is 40 px on screen: alone again, it shows its handles (only the corners, as a small box)
    assert shown == {"picked": ["b2"], "handles": 4, "commits": 0}


@needs_node
def test_shift_and_a_drag_on_empty_space_adds_the_boxes_whole_inside_the_area_with_either_tool():
    shown = dom_run(
        MODULE,
        SETUP
        + TWO
        + """
        const s = make([CAT, DOG]);
        s.surface.dispatchEvent(ev("pointerdown", 10, 10, { shiftKey: true }));
        s.surface.dispatchEvent(ev("pointermove", 150, 110, { shiftKey: true }));
        const area = { shown: !s.draft.hidden, dashed: s.draft.classList.contains("is-area"), readout: !s.readout.hidden };
        s.surface.dispatchEvent(ev("pointerup", 150, 110, { shiftKey: true }));
        const first = { picked: picked(s), hidden: s.draft.hidden };
        EDITOR_API.setTool(s, "box");
        s.surface.dispatchEvent(ev("pointerdown", 190, 190, { shiftKey: true }));
        s.surface.dispatchEvent(ev("pointermove", 110, 110, { shiftKey: true }));
        s.surface.dispatchEvent(ev("pointerup", 110, 110, { shiftKey: true }));
        const both = { picked: picked(s), last: log.selects.at(-1) };
        s.surface.dispatchEvent(ev("pointerdown", 190, 10, { shiftKey: true }));
        s.surface.dispatchEvent(ev("pointerup", 190, 10, { shiftKey: true }));
        return { area, first, both, corner: s.corner !== null, commits: log.commits.length };
        """,
    )
    # the dog box crosses the first area, so only the cat box joins
    assert shown["area"] == {"shown": True, "dashed": True, "readout": False}
    assert shown["first"] == {"picked": ["b1"], "hidden": True}
    assert shown["both"] == {"picked": ["b1", "b2"], "last": None}
    assert shown["corner"] is True  # Shift and a click still starts a box with two clicks
    assert shown["commits"] == 0


@needs_node
def test_shift_and_a_drag_that_starts_on_a_box_draws_the_area_and_never_moves_the_box():
    shown = dom_run(
        MODULE,
        SETUP
        + TWO
        + """
        const s = make([CAT, DOG]);
        shape(s, "b1").dispatchEvent(ev("pointerdown", 30, 30, { shiftKey: true }));
        s.surface.dispatchEvent(ev("pointermove", 190, 190, { shiftKey: true }));
        const area = !s.draft.hidden && s.draft.classList.contains("is-area");
        s.surface.dispatchEvent(ev("pointerup", 190, 190, { shiftKey: true }));
        return { area, picked: picked(s), commits: log.commits.length };
        """,
    )
    # on a dense image every point is inside a box: the area starts there too, and the cat box is not moved
    assert shown == {"area": True, "picked": ["b2"], "commits": 0}
