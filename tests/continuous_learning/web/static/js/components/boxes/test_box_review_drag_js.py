from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import STATIC_DIR, needs_node

MODULE = ("components", "boxes", "box-review-drag.js")
BOXES = STATIC_DIR.joinpath("js", "components", "boxes").as_uri()

SETUP = """
globalThis.CSS = { escape: (v) => String(v) };
const heard = {};
globalThis.addEventListener = (type, fn) => { (heard[type] ??= new Set()).add(fn); };
globalThis.removeEventListener = (type, fn) => { heard[type]?.delete(fn); };
const st = await import("BOXES_URL/box-review-state.js");
const ans = await import("BOXES_URL/box-review-answers.js");
const picked = [], hovered = [];
const s = st.createReviewState({
  host: document.createElement("div"), projectId: "p", type: "detection", session: null,
  classOf: () => undefined, imageId: () => "img", onChange: () => {}, onSaved: () => {}, onChanged: () => {},
  announce: () => {}, onPick: (id) => picked.push(id), onHover: (id) => hovered.push(id),
});
s.shape = ans.BOX_SHAPE;
s.size = { width: 100, height: 100 };
s.items = [
  { id: "big", bbox: [0.1, 0.1, 0.6, 0.6], class_id: "c1", score: 0.9, level: "likely" },
  { id: "small", bbox: [0.2, 0.2, 0.2, 0.2], class_id: "c1", score: 0.9, level: "likely" },
  { id: "busy", bbox: [0.8, 0.8, 0.1, 0.1], class_id: "c1", score: 0.9, level: "likely", pending: true },
];
s.selectedId = "big";
mod.wireSurface(s);
const render = () => ans.BOX_SHAPE.render(s);
render();
const node = (id) => s.surface.children.find((n) => n.dataset.sg === id);
const near = (list) => list.map((v) => Math.round(v * 1000) / 1000);
const press = (target, x, y, extra = {}) => {
  const event = { type: "pointerdown", target, button: 0, clientX: x, clientY: y, pointerType: "mouse",
                  isPrimary: true, bubbles: true, stopped: false,
                  stopPropagation() { this.stopped = true; }, ...extra };
  s.surface.dispatchEvent(event);
  return event;
};
const fire = (type, x, y, target = s.surface) => {
  const event = { type, target, clientX: x, clientY: y, pointerType: "mouse", bubbles: false,
                  stopPropagation() {} };
  const window_only = ["pointerup", "pointercancel"].includes(type);
  if (window_only) {
    (heard[type] ?? []).forEach((fn) => fn(event));
  } else if (heard[type] && target === globalThis) {
    heard[type].forEach((fn) => fn(event));
  } else {
    s.surface.dispatchEvent(event);
  }
};
const drag = (x, y) => [...heard.pointermove].forEach((fn) => fn({ clientX: x, clientY: y }));
const release = () => [...heard.pointerup].forEach((fn) => fn({}));
""".replace("BOXES_URL", BOXES)


@needs_node
def test_set_box_stores_the_geometry_with_the_class_on_screen_and_places_the_node():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        s.edits.set("big", { class_id: "c2", bbox: [0.1, 0.1, 0.6, 0.6] });
        mod.setBox(s, s.items[0], [0.3, 0.4, 0.2, 0.1]);
        return { edit: s.edits.get("big"), left: node("big").style.left, top: node("big").style.top,
                 width: node("big").style.width };
        """,
    )
    assert shown["edit"] == {"class_id": "c2", "bbox": [0.3, 0.4, 0.2, 0.1]}
    assert (shown["left"], shown["top"], shown["width"]) == ("30%", "40%", "20%")


@needs_node
def test_a_press_selects_the_smallest_box_under_the_pointer_and_starts_a_gesture_the_canvas_does_not_pan():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        s.selectedId = null;
        const event = press(node("small"), 30, 30);
        return { selected: s.selectedId, picked, stopped: event.stopped,
                 gesture: s.gesture && s.gesture.item.id,
                 moved: s.gesture.moved, listening: Object.keys(heard).sort() };
        """,
    )
    assert shown["selected"] == "small" and shown["picked"] == ["small"] and shown["stopped"] is True
    assert shown["gesture"] == "small" and shown["moved"] is False
    assert shown["listening"] == ["pointercancel", "pointermove", "pointerup"]


@needs_node
def test_a_press_keeps_the_selected_box_and_ignores_other_buttons_and_pending_boxes():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        press(node("big"), 30, 30);
        const kept = [s.selectedId, picked.length];
        s.gesture = null;
        const right = press(node("big"), 30, 30, { button: 2 });
        const touch = press(node("big"), 30, 30, { pointerType: "touch", isPrimary: false });
        const away = press(s.surface, 30, 30);
        s.selectedId = "small";
        const busy = press(node("big"), 85, 85);
        return { kept, gesture: s.gesture,
                 stopped: [right.stopped, touch.stopped, away.stopped, busy.stopped] };
        """,
    )
    assert shown["kept"] == ["big", 0] and shown["gesture"] is None
    assert shown["stopped"] == [False, False, False, False]


@needs_node
def test_dragging_a_box_moves_it_inside_the_image_and_dropping_enters_the_correct_state():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        press(node("big"), 30, 30);
        drag(31, 31);
        const tiny = [s.gesture.moved, s.edits.has("big")];
        drag(50, 40);
        const moved = near(s.edits.get("big").bbox);
        drag(130, 130);
        const clamped = near(s.edits.get("big").bbox);
        release();
        return { tiny, moved, clamped, editing: s.editing, gesture: s.gesture,
                 left: Object.values(heard).map((x) => x.size),
                 picked };
        """,
    )
    assert shown["tiny"] == [False, False]
    assert shown["moved"] == [0.3, 0.2, 0.6, 0.6]
    assert shown["clamped"] == [0.4, 0.4, 0.6, 0.6]
    assert shown["editing"] is True and shown["gesture"] is None
    assert shown["left"] == [0, 0, 0] and shown["picked"] == []


@needs_node
def test_a_click_without_a_move_goes_on_to_the_next_box_under_the_pointer_and_a_handle_resizes():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        press(node("big"), 30, 30);
        release();
        const first = [s.selectedId, [...picked], s.editing];
        press(node("big"), 30, 30);
        release();
        const second = [s.selectedId, [...picked]];
        const handle = node("big").querySelectorAll("[data-handle]").find((h) => h.dataset.handle === "se");
        press(handle, 70, 70);
        drag(80, 70);
        release();
        return { first, second, size: near(s.edits.get("big").bbox), editing: s.editing };
        """,
    )
    assert shown["first"] == ["small", ["small"], False]
    assert shown["second"] == ["big", ["small", "big"]]
    assert shown["size"][:2] == [0.1, 0.1] and shown["size"][2] > 0.6 and shown["editing"] is True


@needs_node
def test_the_pointer_hovers_the_box_under_it_and_leaving_the_layer_clears_the_hover():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        s.selectedId = null;
        fire("pointermove", 30, 30, node("small"));
        const over = [s.hoverId, [...hovered], node("small").classList.contains("is-hovered")];
        fire("pointermove", 30, 30, node("small"));
        const repeat = hovered.length;
        fire("pointermove", 5, 5, s.surface);
        const off = [s.hoverId, node("small").classList.contains("is-hovered")];
        fire("pointermove", 30, 30, node("small"));
        fire("pointerleave", 0, 0);
        fire("pointerleave", 0, 0);
        return { over, repeat, off, left: s.hoverId, hovered, again: hovered.length };
        """,
    )
    assert shown["over"] == ["small", ["small"], True] and shown["repeat"] == 1
    assert shown["off"] == [None, False]
    assert shown["left"] is None and shown["hovered"] == ["small", None, "small", None]
    assert shown["again"] == 4


@needs_node
def test_a_double_click_on_the_layer_never_reaches_the_canvas_that_would_zoom():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        let stopped = false;
        s.surface.dispatchEvent({ type: "dblclick", target: s.surface, bubbles: false,
                                 stopPropagation() { stopped = true; } });
        return stopped;
        """,
    )
    assert shown is True
