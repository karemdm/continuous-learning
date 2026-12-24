import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import STATIC_DIR, needs_node

MODULE = ("components", "shapes", "polygon-edit.js")
SHAPES_DIR = STATIC_DIR.joinpath("js", "components", "shapes")
URLS = "".join(
    f"const {name} = {json.dumps(SHAPES_DIR.joinpath(file).as_uri())};\n"
    for name, file in (
        ("STATE_URL", "polygon-state.js"),
        ("DOM_URL", "polygon-dom.js"),
        ("POINTER_URL", "polygon-pointer.js"),
    )
)

SETUP = (
    URLS
    + """
const { createState } = await import(STATE_URL);
const dom = await import(DOM_URL);
const { listenPointer } = await import(POINTER_URL);
const noContext = new Proxy({}, { get: () => () => undefined });
Element.prototype.getContext = () => noContext;
globalThis.CSS = { escape: (v) => String(v) };
const log = { commits: [], selects: [], said: [] };
const make = (shapes = [], tool = "select") => {
  const s = createState({
    host: document.createElement("div"),
    onCommit: (next, kind) => log.commits.push({ kind, shapes: next }),
    onSelect: (id) => log.selects.push(id),
    onHover: () => {},
    announce: (text) => log.said.push(text),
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
  listenPointer(s);
  s.surface.rect = { left: 0, top: 0, right: 200, bottom: 200, width: 200, height: 200 };
  s.size = { width: 200, height: 200 };
  s.shapes = shapes;
  s.tool = tool;
  mod.refresh(s);
  return s;
};
const tri = (id, extra = {}) => ({
  id, kind: "polygon", class_id: "c1", source: "human", bbox: [0.1, 0.1, 0.4, 0.4],
  points: [[0.1, 0.1], [0.5, 0.1], [0.5, 0.5]], holes: [], ...extra,
});
const tap = (s, x, y, time) => mod.tap(s, [x, y], { timeStamp: time, clientX: x * 200, clientY: y * 200 });
const handles = (s) => s.handles.querySelectorAll(".poly-vertex").length;
"""
)


@needs_node
def test_commit_hands_over_deep_copies_and_drops_the_outline_of_an_edited_polygon():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const traced = tri("a", { outline: [[[0, 0]]] });
        const s = make([traced]);
        const moved = { ...traced, points: [[0.2, 0.2], [0.5, 0.1], [0.5, 0.5]] };
        mod.commit(s, [moved], "point");
        const dropped = s.shapes[0].outline === undefined;
        log.commits[0].shapes[0].points[0][0] = 0.99;
        const kept = { ...traced, tolerance: 3 };
        mod.commit(s, [kept], "simplify");
        return {
          kind: log.commits.map((c) => c.kind),
          outline: [dropped, log.commits[1].shapes[0].outline !== undefined],
          own: s.shapes[0].points[0],
          taken: [...s.taken],
          drawn: s.shapesGroup.children.length,
        };
        """,
    )
    assert shown["kind"] == ["point", "simplify"]
    assert shown["outline"] == [True, True]
    assert shown["own"] == [0.1, 0.1]
    assert shown["taken"] == ["a"]
    assert shown["drawn"] == 1


@needs_node
def test_select_marks_the_shape_shows_its_handles_and_ignores_unknown_ids():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const s = make([tri("a"), tri("b", { bbox: [0.6, 0.6, 0.3, 0.3] })]);
        mod.select(s, "a");
        const classes = () => s.shapesGroup.children.map((g) => g.getAttribute("class"));
        const first = { selected: s.selectedId, classes: classes(), handles: handles(s),
          convert: s.convertButton.hidden };
        s.picked = new Set(["0:1"]);
        mod.select(s, "b");
        const second = { selected: s.selectedId, picked: s.picked.size, handles: handles(s) };
        mod.select(s, "missing");
        return { first, second, last: s.selectedId, hudHidden: s.hud.hidden, calls: log.selects,
          convertAfter: s.convertButton.hidden };
        """,
    )
    assert shown["first"]["selected"] == "a"
    assert shown["first"]["classes"] == ["poly-shape is-selected", "poly-shape"]
    assert shown["first"]["handles"] == 3
    assert shown["first"]["convert"] is False
    assert shown["second"] == {"selected": "b", "picked": 0, "handles": 3}
    assert shown["last"] is None
    assert shown["calls"] == ["a", "b", None]
    assert shown["convertAfter"] is True


@needs_node
def test_close_adds_a_polygon_of_the_current_class_and_selects_it():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const s = make([], "polygon");
        mod.close(s);
        const idle = log.commits.length;
        s.draft = { points: [[0.2, 0.2], [0.6, 0.2]], cursor: null };
        mod.close(s);
        const short = { commits: log.commits.length, hud: s.hudText.textContent, kept: s.draft !== null };
        s.draft = { points: [[0.2, 0.2], [0.6, 0.2], [0.6, 0.6]], cursor: null };
        mod.close(s);
        const [commit] = log.commits;
        return {
          idle, short, kind: commit.kind, count: commit.shapes.length,
          shape: { kind: commit.shapes[0].kind, cls: commit.shapes[0].class_id,
            source: commit.shapes[0].source, points: commit.shapes[0].points.length,
            bbox: commit.shapes[0].bbox.map((v) => Math.round(v * 100) / 100) },
          selected: s.selectedId === commit.shapes[0].id, draft: s.draft, calls: log.selects.length,
        };
        """,
    )
    assert shown["idle"] == 0
    assert shown["short"] == {"commits": 0, "hud": "ui.shapes.needs_three", "kept": True}
    assert (shown["kind"], shown["count"]) == ("add", 1)
    assert shown["shape"] == {
        "kind": "polygon",
        "cls": "c1",
        "source": "human",
        "points": 3,
        "bbox": [0.2, 0.2, 0.4, 0.4],
    }
    assert shown["selected"] is True
    assert shown["draft"] is None
    assert shown["calls"] == 1


@needs_node
def test_closing_in_cut_mode_makes_a_hole_only_inside_the_selected_polygon():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const s = make([tri("a", { bbox: [0.1, 0.1, 0.8, 0.8], points: [[0.1, 0.1], [0.9, 0.1], [0.9,
          0.9]] })],
          "polygon");
        mod.select(s, "a");
        mod.setMode(s, "cut");
        const modes = [s.addButton.getAttribute("aria-pressed"), s.cutButton.getAttribute("aria-pressed")];
        s.draft = { points: [[0.05, 0.9], [0.1, 0.95], [0.05, 0.95]], cursor: null };
        mod.close(s);
        const outside = { commits: log.commits.length, hud: s.hudText.textContent, mode: s.mode };
        s.draft = { points: [[0.6, 0.2], [0.8, 0.2], [0.8, 0.4]], cursor: null };
        mod.close(s);
        const commit = log.commits[0];
        return {
          modes, outside, kind: commit.kind, holes: commit.shapes[0].holes.length,
          rings: s.handles.querySelectorAll(".poly-vertex").length,
          mode: s.mode, pressed: s.addButton.getAttribute("aria-pressed"),
          hatched: s.shapesGroup.querySelectorAll(".poly-hole").length,
        };
        """,
    )
    assert shown["modes"] == ["false", "true"]
    assert shown["outside"] == {"commits": 0, "hud": "ui.shapes.cut.outside", "mode": "cut"}
    assert shown["kind"] == "hole"
    assert shown["holes"] == 1
    assert shown["rings"] == 6
    assert shown["mode"] == "add"
    assert shown["pressed"] == "true"
    assert shown["hatched"] == 1


@needs_node
def test_taps_build_the_draft_and_a_tap_on_the_first_vertex_closes_it():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const s = make([], "polygon");
        tap(s, 0.2, 0.2, 1000);
        tap(s, 0.6, 0.2, 3000);
        const two = { points: s.draft.points.length, hud: s.hudCount.textContent,
          vertices: s.handles.querySelectorAll(".poly-vertex.is-draft").length,
            close: s.closeButton.disabled };
        tap(s, 0.6, 0.6, 5000);
        const ready = { close: s.closeButton.disabled, first: s.handles.firstChild.getAttribute("class") };
        tap(s, 0.2, 0.2, 7000);
        return { two, ready, draft: s.draft, kinds: log.commits.map((c) => c.kind),
          points: log.commits[0].shapes[0].points.map((p) => p.map((v) => Math.round(v * 100) / 100)) };
        """,
    )
    assert shown["two"] == {
        "points": 2,
        "hud": "ui.shapes.points",
        "vertices": 2,
        "close": True,
    }
    assert shown["ready"] == {"close": False, "first": "poly-vertex is-draft is-first"}
    assert shown["draft"] is None
    assert shown["kinds"] == ["add"]
    assert shown["points"] == [[0.2, 0.2], [0.6, 0.2], [0.6, 0.6]]


@needs_node
def test_removing_the_last_point_shrinks_the_draft_until_it_is_gone():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const s = make([], "polygon");
        const none = mod.removeLastPoint(s);
        tap(s, 0.2, 0.2, 1000);
        tap(s, 0.6, 0.2, 3000);
        mod.close(s);
        const said = s.message?.key;
        const first = mod.removeLastPoint(s);
        const left = { points: s.draft.points.length, vertices: handles(s), message: s.message };
        const second = mod.removeLastPoint(s);
        return { none, said, first, second, left, draft: s.draft, vertices: handles(s),
          band: s.draftGroup.children.length };
        """,
    )
    assert shown["none"] is False
    assert shown["first"] is True
    assert shown["second"] is True
    assert shown["said"] == "ui.shapes.needs_three"
    assert shown["left"] == {"points": 1, "vertices": 1, "message": None}
    assert shown["draft"] is None
    assert shown["vertices"] == 0
    assert shown["band"] == 0


@needs_node
def test_vertex_and_edge_lookups_find_what_is_under_the_pointer_of_the_selected_polygon():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const s = make([tri("a")]);
        const unselected = [mod.vertexAt(s, [0.1, 0.1]), mod.edgeAt(s, [0.3, 0.1])];
        mod.select(s, "a");
        const near = mod.vertexAt(s, [0.51, 0.11]);
        const edge = mod.edgeAt(s, [0.3, 0.11]);
        const onVertex = mod.edgeAt(s, [0.1, 0.1]);
        return { unselected, near: [near.ring, near.index], edge: [edge.ring, edge.index,
          Math.round(edge.point[0] * 100) / 100, Math.round(edge.point[1] * 100) / 100],
          far: mod.vertexAt(s, [0.3, 0.3]), onVertex, awayFromEdge: mod.edgeAt(s, [0.3, 0.2]) };
        """,
    )
    assert shown["unselected"] == [None, None]
    assert shown["near"] == [0, 1]
    assert shown["edge"] == [0, 0, 0.3, 0.1]
    assert shown["far"] is None
    assert shown["onVertex"] is None
    assert shown["awayFromEdge"] is None


@needs_node
def test_a_vertex_drag_picks_the_vertex_and_commit_selecting_reports_a_new_selection():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const s = make([tri("a"), tri("b")]);
        mod.select(s, "a");
        const press = (extra) => ({ shiftKey: false, pointerType: "mouse", clientX: 20, clientY: 20,
          ...extra });
        mod.startVertexDrag(s, press({}), [0.1, 0.1], "0:0");
        const plain = { kind: s.gesture.kind, picked: [...s.picked], origin: s.gesture.origin[0].length,
          marked: s.handles.querySelectorAll(".poly-vertex.is-picked").length };
        mod.startVertexDrag(s, press({ shiftKey: true }), [0.5, 0.1], "0:1");
        const more = { picked: [...s.picked].sort(), shift: s.gesture.shift };
        mod.commitSelecting(s, s.shapes, "mask", "b");
        const after = { selected: s.selectedId, picked: s.picked.size, selects: log.selects,
          kind: log.commits[0].kind };
        mod.commitSelecting(s, s.shapes, "mask", "b");
        return { plain, more, after, selectsAfterRepeat: log.selects.length };
        """,
    )
    assert shown["plain"] == {"kind": "vertex", "picked": ["0:0"], "origin": 3, "marked": 1}
    assert shown["more"] == {"picked": ["0:0", "0:1"], "shift": True}
    assert shown["after"] == {"selected": "b", "picked": 0, "selects": ["a", "b"], "kind": "mask"}
    assert shown["selectsAfterRepeat"] == 2
