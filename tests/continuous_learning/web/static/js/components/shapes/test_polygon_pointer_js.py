import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import STATIC_DIR, needs_node

MODULE = ("components", "shapes", "polygon-pointer.js")
SHAPES_DIR = STATIC_DIR.joinpath("js", "components", "shapes")
URLS = "".join(
    f"const {name} = {json.dumps(SHAPES_DIR.joinpath(file).as_uri())};\n"
    for name, file in (
        ("STATE_URL", "polygon-state.js"),
        ("DOM_URL", "polygon-dom.js"),
        ("EDIT_URL", "polygon-edit.js"),
    )
)

SETUP = (
    URLS
    + """
const { createState } = await import(STATE_URL);
const dom = await import(DOM_URL);
const edit = await import(EDIT_URL);
const noContext = new Proxy({}, { get: () => () => undefined });
Element.prototype.getContext = () => noContext;
globalThis.CSS = { escape: (v) => String(v) };
const log = { commits: [], selects: [], hovers: [] };
const make = (shapes = [], tool = "select") => {
  const s = createState({
    host: document.createElement("div"),
    onCommit: (next, kind) => log.commits.push({ kind, shapes: next }),
    onSelect: (id) => log.selects.push(id),
    onHover: (id) => log.hovers.push(id),
    currentClass: () => ({ id: "c1", name: "cat", color: "#ff0000" }),
    classOf: (id) => ({ id, name: id, color: "#ff0000" }),
    digitOf: () => null,
    maskUrl: () => null,
  });
  dom.buildSurface(s);
  dom.buildHud(s);
  dom.buildPolygonOptions(s);
  dom.buildTools(s);
  dom.wireOptions(s);
  mod.listenPointer(s);
  s.surface.rect = { left: 0, top: 0, right: 200, bottom: 200, width: 200, height: 200 };
  s.size = { width: 200, height: 200 };
  s.shapes = shapes;
  s.tool = tool;
  edit.refresh(s);
  return s;
};
const tri = (id, extra = {}) => ({
  id, kind: "polygon", class_id: "c1", source: "human", bbox: [0.1, 0.1, 0.4, 0.4],
  points: [[0.1, 0.1], [0.5, 0.1], [0.5, 0.5]], holes: [], ...extra,
});
const ev = (type, x, y, extra = {}) => Object.assign(
  new Event(type, { bubbles: true, cancelable: true }),
  { button: 0, clientX: x, clientY: y, pointerId: 1, pointerType: "mouse", isPrimary: true },
  extra,
);
const fire = (node, type, x, y, extra) => node.dispatchEvent(ev(type, x, y, extra));
const click = (s, x, y) => {
  fire(s.surface, "pointerdown", x, y);
  fire(s.surface, "pointerup", x, y);
};
const round = (points) => points.map((p) => p.map((v) => Math.round(v * 1000) / 1000));
const vertex = (s, index) => s.handles.querySelector(`.poly-vertex[data-index="${index}"]`);
"""
)


@needs_node
def test_clicks_with_the_polygon_tool_build_a_draft_and_the_first_vertex_closes_it():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const s = make([], "polygon");
        click(s, 40, 40);
        click(s, 120, 40);
        const draft = { points: s.draft.points.length, vertices: s.handles.children.length,
          paths: s.draftGroup.children.length };
        click(s, 120, 120);
        click(s, 40, 40);
        return { draft, after: s.draft, kinds: log.commits.map((c) => c.kind),
          points: round(log.commits[0].shapes[0].points), selected: log.selects.length,
          gesture: s.gesture };
        """,
    )
    assert shown["draft"] == {"points": 2, "vertices": 2, "paths": 5}
    assert shown["after"] is None
    assert shown["kinds"] == ["add"]
    assert shown["points"] == [[0.2, 0.2], [0.6, 0.2], [0.6, 0.6]]
    assert shown["selected"] == 1
    assert shown["gesture"] is None


@needs_node
def test_moving_the_pointer_shows_the_swatch_and_the_rubber_band_until_it_leaves():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const s = make([], "polygon");
        fire(s.surface, "pointermove", 100, 100);
        const idle = { swatch: s.swatch.hidden, left: s.swatch.style.left,
          color: s.swatch.style.getPropertyValue("--c") };
        click(s, 40, 40);
        fire(s.surface, "pointermove", 140, 60);
        const band = { cursor: s.draft.cursor.map((v) => Math.round(v * 100) / 100),
          classes: s.draftGroup.children.map((c) => c.getAttribute("class")) };
        fire(s.surface, "pointerleave", 0, 0);
        return { idle, band, hiddenAfter: s.swatch.hidden };
        """,
    )
    assert shown["idle"] == {"swatch": False, "left": "50%", "color": "#ff0000"}
    assert shown["band"]["cursor"] == [0.7, 0.3]
    assert shown["band"]["classes"] == ["poly-white", "poly-draft-line", "poly-white", "poly-band"]
    assert shown["hiddenAfter"] is True


@needs_node
def test_a_double_click_closes_the_polygon_being_drawn():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const s = make([], "polygon");
        click(s, 40, 40);
        click(s, 120, 40);
        click(s, 120, 120);
        click(s, 100, 160);
        click(s, 100, 160);
        const stopped = ev("dblclick", 100, 160);
        const outer = [];
        s.host.addEventListener("dblclick", () => outer.push(1));
        s.surface.dispatchEvent(stopped);
        return { draft: s.draft, kinds: log.commits.map((c) => c.kind),
          count: log.commits[0].shapes[0].points.length, bubbled: outer.length };
        """,
    )
    assert shown["draft"] is None
    assert shown["kinds"] == ["add"]
    assert shown["count"] >= 3
    assert shown["bubbled"] == 0


@needs_node
def test_pressing_with_the_select_tool_selects_the_shape_and_empty_space_deselects():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const s = make([tri("a")]);
        click(s, 20, 160);
        const miss = { selected: s.selectedId, calls: log.selects.length };
        click(s, 80, 40);
        const hit = { selected: s.selectedId, handles: s.handles.children.length,
          cls: s.shapesGroup.firstChild.getAttribute("class") };
        click(s, 20, 160);
        return { miss, hit, after: s.selectedId, calls: log.selects,
          cls: s.shapesGroup.firstChild.getAttribute("class"), handles: s.handles.children.length };
        """,
    )
    assert shown["miss"] == {"selected": None, "calls": 0}
    assert shown["hit"] == {"selected": "a", "handles": 3, "cls": "poly-shape is-selected"}
    assert shown["after"] is None
    assert shown["calls"] == ["a", None]
    assert shown["cls"] == "poly-shape"
    assert shown["handles"] == 0


@needs_node
def test_hovering_marks_the_shape_under_the_pointer_and_dims_the_others():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const s = make([tri("a"), tri("b", { bbox: [0.6, 0.6, 0.3, 0.3],
          points: [[0.6, 0.6], [0.9, 0.6], [0.9, 0.9], [0.6, 0.9]] })]);
        const classes = () => Object.fromEntries(s.shapesGroup.children.map((g) =>
          [g.getAttribute("data-shape"), g.getAttribute("class")]));
        fire(s.surface, "pointermove", 80, 40);
        const over = { hover: s.hoverId, classes: classes(), chips: s.chips.children.length };
        fire(s.surface, "pointermove", 20, 180);
        const away = { hover: s.hoverId, classes: classes() };
        fire(s.surface, "pointermove", 160, 160);
        fire(s.surface, "pointerleave", 0, 0);
        return { over, away, calls: log.hovers, final: classes() };
        """,
    )
    assert shown["over"]["hover"] == "a"
    assert shown["over"]["classes"] == {
        "a": "poly-shape is-hovered",
        "b": "poly-shape is-dimmed",
    }
    assert shown["away"] == {"hover": None, "classes": {"a": "poly-shape", "b": "poly-shape"}}
    assert shown["calls"] == ["a", None, "b", None]
    assert shown["final"] == {"a": "poly-shape", "b": "poly-shape"}


@needs_node
def test_dragging_a_polygon_moves_all_its_vertices_and_commits_once_on_release():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const s = make([tri("a")]);
        fire(s.surface, "pointerdown", 80, 40);
        fire(s.surface, "pointermove", 100, 40);
        fire(s.surface, "pointermove", 120, 60);
        const live = { commits: log.commits.length, points: round(s.shapes[0].points),
          d: s.shapesGroup.querySelector(".poly-line").getAttribute("d") };
        fire(s.surface, "pointerup", 120, 60);
        const still = tri("a");
        return { live, kinds: log.commits.map((c) => c.kind), done: round(log.commits[0].shapes[0].points),
          gesture: s.gesture, original: round(still.points) };
        """,
    )
    assert shown["live"]["commits"] == 0
    assert shown["live"]["points"] == [[0.3, 0.2], [0.7, 0.2], [0.7, 0.6]]
    assert shown["live"]["d"].startswith("M")
    assert shown["kinds"] == ["move"]
    assert shown["done"] == [[0.3, 0.2], [0.7, 0.2], [0.7, 0.6]]
    assert shown["gesture"] is None


@needs_node
def test_dragging_a_vertex_handle_moves_only_that_vertex_and_cancel_puts_it_back():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const s = make([tri("a")]);
        edit.select(s, "a");
        fire(vertex(s, 1), "pointerdown", 100, 20);
        fire(s.surface, "pointermove", 120, 10);
        const live = { commits: log.commits.length, point: round(s.shapes[0].points)[1],
          picked: [...s.picked] };
        fire(s.surface, "pointerup", 120, 10);
        const committed = { kinds: log.commits.map((c) => c.kind),
          points: round(log.commits[0].shapes[0].points) };
        fire(vertex(s, 0), "pointerdown", 20, 20);
        fire(s.surface, "pointermove", 60, 100);
        fire(s.surface, "pointercancel", 60, 100);
        return { live, committed, commitsAfterCancel: log.commits.length,
          restored: round(s.shapes[0].points) };
        """,
    )
    assert shown["live"] == {"commits": 0, "point": [0.6, 0.05], "picked": ["0:1"]}
    assert shown["committed"] == {
        "kinds": ["point"],
        "points": [[0.1, 0.1], [0.6, 0.05], [0.5, 0.5]],
    }
    assert shown["commitsAfterCancel"] == 1
    assert shown["restored"] == [[0.1, 0.1], [0.6, 0.05], [0.5, 0.5]]


@needs_node
def test_clicking_the_edge_handle_inserts_a_vertex_and_shift_click_picks_several():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const s = make([tri("a")]);
        edit.select(s, "a");
        fire(s.surface, "pointermove", 60, 21);
        const handle = s.handles.querySelector(".poly-edge");
        const edge = { found: handle !== null, ring: handle.getAttribute("data-ring"),
          at: handle.getAttribute("data-edge") };
        fire(handle, "pointerdown", 60, 21);
        fire(s.surface, "pointerup", 60, 21);
        const added = round(log.commits[0].shapes[0].points);
        edit.select(s, null);
        edit.select(s, "a");
        fire(vertex(s, 0), "pointerdown", 20, 20);
        fire(s.surface, "pointerup", 20, 20);
        fire(vertex(s, 1), "pointerdown", 60, 20, { shiftKey: true });
        fire(s.surface, "pointerup", 60, 20, { shiftKey: true });
        const picked = [...s.picked].sort();
        fire(vertex(s, 1), "pointerdown", 60, 20, { shiftKey: true });
        fire(s.surface, "pointerup", 60, 20, { shiftKey: true });
        return { edge, added, picked, released: [...s.picked], commits: log.commits.length };
        """,
    )
    assert shown["edge"] == {"found": True, "ring": "0", "at": "0"}
    assert [round(v, 2) for v in shown["added"][1]] == [0.3, 0.1]
    assert len(shown["added"]) == 4
    assert shown["picked"] == ["0:0", "0:1"]
    assert shown["released"] == ["0:0"]
    assert shown["commits"] == 1


@needs_node
def test_the_pan_tool_and_a_second_finger_leave_the_shapes_alone():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const s = make([tri("a")], "pan");
        click(s, 80, 40);
        const pan = { selected: s.selectedId, gesture: s.gesture };
        s.tool = "polygon";
        const touch = { pointerType: "touch" };
        fire(s.surface, "pointerdown", 40, 40, { ...touch, pointerId: 1 });
        const one = s.gesture !== null;
        fire(s.surface, "pointerdown", 120, 120, { ...touch, pointerId: 2, isPrimary: false });
        const two = { gesture: s.gesture, fingers: s.fingers.size };
        fire(s.surface, "pointerup", 120, 120, { ...touch, pointerId: 2 });
        fire(s.surface, "pointerup", 40, 40, { ...touch, pointerId: 1 });
        return { pan, one, two, draft: s.draft, fingers: s.fingers.size, commits: log.commits.length };
        """,
    )
    assert shown["pan"] == {"selected": None, "gesture": None}
    assert shown["one"] is True
    assert shown["two"] == {"gesture": None, "fingers": 2}
    assert shown["draft"] is None
    assert shown["fingers"] == 0
    assert shown["commits"] == 0


@needs_node
def test_shift_or_ctrl_and_a_click_select_several_shapes_and_a_drag_moves_them_all_as_one_change():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const far = tri("b", { points: [[0.6, 0.6], [0.9, 0.6], [0.9, 0.9]], bbox: [0.6, 0.6, 0.3, 0.3] });
        const s = make([tri("a"), far]);
        const picked = () => s.shapesGroup.querySelectorAll(".poly-shape.is-selected")
          .map((n) => n.dataset.shape);
        fire(s.surface, "pointerdown", 80, 40);
        fire(s.surface, "pointerup", 80, 40);
        fire(s.surface, "pointerdown", 170, 160, { shiftKey: true });
        fire(s.surface, "pointerup", 170, 160, { shiftKey: true });
        const both = { picked: picked(), handles: s.handles.children.length, told: log.selects.at(-1) };
        fire(s.surface, "pointerdown", 80, 40);
        fire(s.surface, "pointermove", 100, 40);
        fire(s.surface, "pointerup", 100, 40);
        const moved = log.commits.map((c) => [c.kind, c.shapes.map((shape) => round(shape.points)[0])]);
        fire(s.surface, "pointerdown", 80, 40, { ctrlKey: true });
        fire(s.surface, "pointerup", 80, 40, { ctrlKey: true });
        const out = picked();
        fire(s.surface, "pointerdown", 10, 190, { shiftKey: true });
        fire(s.surface, "pointerup", 10, 190, { shiftKey: true });
        const kept = picked();
        fire(s.surface, "pointerdown", 80, 40, { shiftKey: true });
        fire(s.surface, "pointerup", 80, 40, { shiftKey: true });
        const again = picked();
        fire(s.surface, "pointerdown", 190, 140);
        fire(s.surface, "pointerup", 190, 140);
        return { both, moved, out, kept, again, alone: picked(), handles: s.handles.children.length > 0 };
        """,
    )
    assert shown["both"] == {"picked": ["a", "b"], "handles": 0, "told": None}
    assert shown["moved"] == [["move", [[0.2, 0.1], [0.7, 0.6]]]]
    assert shown["out"] == ["b"]
    assert shown["kept"] == ["b"]  # Shift on empty space keeps the selection
    assert shown["again"] == ["a", "b"]
    assert shown["alone"] == ["b"]  # a click on one of several selected shapes keeps that one alone
    assert shown["handles"] is True


@needs_node
def test_shift_and_a_drag_on_empty_space_adds_the_shapes_whole_inside_the_area():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const far = tri("b", { points: [[0.6, 0.6], [0.9, 0.6], [0.9, 0.9]], bbox: [0.6, 0.6, 0.3, 0.3] });
        const s = make([tri("a"), far]);
        const picked = () => s.shapesGroup.querySelectorAll(".poly-shape.is-selected")
          .map((n) => n.dataset.shape);
        fire(s.surface, "pointerdown", 10, 10, { shiftKey: true });
        fire(s.surface, "pointermove", 150, 110, { shiftKey: true });
        const mark = s.areaMark;
        const live = { shown: !mark.hidden, left: mark.style.left, width: mark.style.width };
        fire(s.surface, "pointerup", 150, 110, { shiftKey: true });
        const first = { picked: picked(), hidden: s.areaMark.hidden };
        fire(s.surface, "pointerdown", 195, 195, { shiftKey: true });
        fire(s.surface, "pointermove", 110, 110, { shiftKey: true });
        fire(s.surface, "pointerup", 110, 110, { shiftKey: true });
        const both = { picked: picked(), told: log.selects.at(-1), handles: s.handles.children.length };
        fire(s.surface, "pointerdown", 195, 5, { shiftKey: true });
        fire(s.surface, "pointerup", 195, 5, { shiftKey: true });
        return { live, first, both, kept: picked(), commits: log.commits.length };
        """,
    )
    assert shown["live"] == {"shown": True, "left": "5%", "width": "70%"}
    # the second triangle crosses the first area, so only the first one joins
    assert shown["first"] == {"picked": ["a"], "hidden": True}
    assert shown["both"] == {"picked": ["a", "b"], "told": None, "handles": 0}
    assert shown["kept"] == ["a", "b"]  # Shift and a click on empty space keeps the selection
    assert shown["commits"] == 0


@needs_node
def test_shift_and_a_drag_that_starts_on_a_shape_draws_the_area_and_never_moves_the_shape():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const far = tri("b", { points: [[0.6, 0.6], [0.9, 0.6], [0.9, 0.9]], bbox: [0.6, 0.6, 0.3, 0.3] });
        const s = make([tri("a"), far]);
        const picked = () => s.shapesGroup.querySelectorAll(".poly-shape.is-selected")
          .map((n) => n.dataset.shape);
        fire(s.surface, "pointerdown", 80, 40, { shiftKey: true });
        fire(s.surface, "pointermove", 195, 195, { shiftKey: true });
        fire(s.surface, "pointerup", 195, 195, { shiftKey: true });
        const area = picked();
        fire(s.surface, "pointerdown", 80, 40, { shiftKey: true });
        fire(s.surface, "pointerup", 80, 40, { shiftKey: true });
        return { area, click: picked(), commits: log.commits.length };
        """,
    )
    # the area takes the far triangle only; a Shift + click on the first one then adds it
    assert shown == {"area": ["b"], "click": ["a", "b"], "commits": 0}
