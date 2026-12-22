import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import STATIC_DIR, needs_node

MODULE = ("components", "shapes", "polygon-view.js")
SHAPES_DIR = STATIC_DIR.joinpath("js", "components", "shapes")
URLS = "".join(
    f"const {name} = {json.dumps(SHAPES_DIR.joinpath(file).as_uri())};\n"
    for name, file in (("STATE_URL", "polygon-state.js"), ("DOM_URL", "polygon-dom.js"))
)

SETUP = (
    URLS
    + """
const { createState } = await import(STATE_URL);
const dom = await import(DOM_URL);
const noContext = new Proxy({}, { get: () => () => undefined });
Element.prototype.getContext = () => noContext;
const CLASSES = {
  c1: { id: "c1", name: "cat", color: "#ff0000" },
  c2: { id: "c2", name: "dog", color: "#0000ff" },
};
const make = (shapes = [], tool = "select") => {
  const s = createState({
    host: document.createElement("div"),
    onCommit: () => {},
    onSelect: () => {},
    onHover: () => {},
    currentClass: () => CLASSES.c1,
    classOf: (id) => CLASSES[id],
    digitOf: (id) => (id === "c1" ? 1 : null),
    maskUrl: () => null,
  });
  dom.buildSurface(s);
  dom.buildHud(s);
  dom.buildPolygonOptions(s);
  dom.buildTools(s);
  dom.wireOptions(s);
  s.surface.rect = { left: 0, top: 0, right: 200, bottom: 100, width: 200, height: 100 };
  s.size = { width: 400, height: 200 };
  s.shapes = shapes;
  s.tool = tool;
  return s;
};
const tri = (id, extra = {}) => ({
  id, kind: "polygon", class_id: "c1", source: "human", bbox: [0.1, 0.1, 0.4, 0.4],
  points: [[0.1, 0.1], [0.5, 0.1], [0.5, 0.5]], holes: [], ...extra,
});
const klass = (node) => node.getAttribute("class");
const groups = (s) => Object.fromEntries(s.shapesGroup.children.map((g) =>
  [g.getAttribute("data-shape"), g]));
const paths = (node) => node.children.map(klass);
"""
)


@needs_node
def test_draw_shapes_paints_one_group_per_visible_shape_in_the_class_colour():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const s = make([tri("a"), tri("b", { class_id: "c2", bbox: [0, 0, 0.2, 0.2],
          points: [[0, 0], [0.2, 0], [0.2, 0.2]] }), tri("h")]);
        s.hiddenIds.add("h");
        mod.drawShapes(s);
        const found = groups(s);
        return {
          ids: Object.keys(found).sort(),
          box: s.drawing.getAttribute("viewBox"),
          unit: s.drawing.style.getPropertyValue("--u"),
          paths: paths(found.a),
          d: found.a.querySelector(".poly-line").getAttribute("d"),
          fill: found.a.querySelector(".poly-fill").getAttribute("fill-rule"),
          colours: [found.a.style.cssText, found.b.style.cssText],
        };
        """,
    )
    assert shown["ids"] == ["a", "b"]
    assert shown["box"] == "0 0 400 200"
    assert shown["unit"] == "2"
    assert shown["paths"] == ["poly-fill", "poly-white", "poly-black", "poly-line"]
    assert shown["d"] == "M40 20L200 20L200 100Z"
    assert shown["fill"] == "evenodd"
    assert shown["colours"] == ["--c: #ff0000", "--c: #0000ff"]


@needs_node
def test_a_selected_polygon_keeps_one_frame_and_its_holes_a_hatch_while_others_stay_plain():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const holed = tri("a", { holes: [[[0.3, 0.12], [0.45, 0.12], [0.45, 0.3]]] });
        const s = make([holed, tri("b")]);
        mod.drawShapes(s);
        const before = { plain: s.shapesGroup.querySelectorAll(".poly-ring-selected").length,
          holes: s.shapesGroup.querySelectorAll(".poly-hole").length };
        s.selectedId = "a"; s.group = new Set(["a"]);
        mod.drawShapes(s);
        const found = groups(s);
        const hole = found.a.querySelector(".poly-hole");
        return { before, selected: klass(found.a), other: klass(found.b), paths: paths(found.a),
          hole: hole.style.cssText, outer: found.a.querySelector(".poly-fill").getAttribute("d"),
          otherPaths: paths(found.b).length, pattern: s.hatch.getAttribute("id"),
            hatch: s.hatch.getAttribute("width") };
        """,
    )
    assert shown["before"] == {"plain": 0, "holes": 0}
    assert shown["selected"] == "poly-shape is-selected"
    assert shown["other"] == "poly-shape"
    # no ring around the outline: the same lines as any polygon
    assert shown["paths"][:4] == ["poly-fill", "poly-white", "poly-black", "poly-line"]
    assert shown["paths"].count("poly-hole") == 1
    assert shown["hole"].startswith("fill: url(#poly-hatch-")
    assert shown["outer"].count("M") == 2  # the outer ring and the hole share one path
    assert shown["otherPaths"] == 4
    assert shown["hatch"] == "12"


@needs_node
def test_hover_and_class_isolation_dim_the_shapes_that_are_not_the_focus():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const s = make([tri("a"), tri("b", { class_id: "c2" }), tri("c")]);
        const classes = () => Object.fromEntries(Object.entries(groups(s)).map(([id, g]) => [id, klass(g)]));
        s.hoverId = "a";
        mod.drawShapes(s);
        const hovered = classes();
        s.hoverId = null;
        s.isolatedClass = "c2";
        mod.drawShapes(s);
        const isolated = classes();
        s.selectedId = "a"; s.group = new Set(["a"]);
        mod.drawShapes(s);
        return { hovered, isolated, selected: classes() };
        """,
    )
    assert shown["hovered"] == {
        "a": "poly-shape is-hovered",
        "b": "poly-shape is-dimmed",
        "c": "poly-shape is-dimmed",
    }
    assert shown["isolated"] == {
        "a": "poly-shape is-dimmed",
        "b": "poly-shape",
        "c": "poly-shape is-dimmed",
    }
    assert shown["selected"]["a"] == "poly-shape is-selected"
    assert shown["selected"]["b"] == "poly-shape"


@needs_node
def test_a_mask_has_no_frame_around_its_box_idle_hovered_or_selected():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const mask = { id: "m", kind: "mask", class_id: "c1", source: "human", bbox: [0.25, 0.5, 0.5, 0.25] };
        const s = make([mask]);
        mod.drawShapes(s);
        const idle = paths(groups(s).m);
        s.selectedId = "m"; s.group = new Set(["m"]);
        mod.drawShapes(s);
        const selected = paths(groups(s).m);
        s.selectedId = null; s.group = new Set();
        s.hoverId = "m";
        mod.drawShapes(s);
        const group = groups(s).m.getAttribute("class");
        return { idle, selected, hovered: paths(groups(s).m), group };
        """,
    )
    # the outline of a mask is on its layer: no frame around its box, which would read as a box
    assert shown["idle"] == []
    assert shown["selected"] == []
    assert shown["hovered"] == []
    assert shown["group"] == "poly-shape is-hovered"


@needs_node
def test_handles_follow_the_selected_polygon_its_picked_vertices_and_the_edge_under_the_pointer():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const s = make([tri("a", { holes: [[[0.3, 0.12], [0.45, 0.12], [0.45, 0.3]]] })]);
        mod.drawHandles(s);
        const none = s.handles.children.length;
        s.selectedId = "a"; s.group = new Set(["a"]);
        s.picked = new Set(["0:1", "1:0"]);
        s.edgeHover = { ring: 0, index: 2, point: [0.3, 0.3] };
        mod.drawHandles(s);
        const vertices = s.handles.querySelectorAll(".poly-vertex");
        const edge = s.handles.querySelector(".poly-edge");
        const picked = vertices.filter((v) => v.classList.contains("is-picked"))
          .map((v) => `${v.getAttribute("data-ring")}:${v.getAttribute("data-index")}`);
        const out = { none, count: vertices.length, picked, title: vertices[4].title,
          left: vertices[1].style.left, top: vertices[1].style.top,
          edge: [edge.getAttribute("data-ring"), edge.getAttribute("data-edge"), edge.style.left] };
        s.tool = "pan";
        mod.drawHandles(s);
        return { ...out, pan: s.handles.children.length };
        """,
    )
    assert shown["none"] == 0
    assert shown["count"] == 6
    assert shown["picked"] == ["0:1", "1:0"]
    assert shown["title"] == "ui.shapes.point"
    assert (shown["left"], shown["top"]) == ("50%", "10%")
    assert shown["edge"] == ["0", "2", "30%"]
    assert shown["pan"] == 0


@needs_node
def test_the_draft_shows_its_vertices_the_rubber_band_and_a_ready_first_vertex():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const s = make([], "polygon");
        mod.drawDraft(s);
        const idle = s.draftGroup.children.length;
        s.draft = { points: [[0.2, 0.2]], cursor: [0.4, 0.2] };
        mod.drawDraft(s);
        const one = paths(s.draftGroup);
        s.draft = { points: [[0.2, 0.2], [0.6, 0.2], [0.6, 0.6]], cursor: [0.21, 0.21] };
        mod.drawDraft(s);
        const many = { paths: paths(s.draftGroup),
          ghost: s.draftGroup.querySelector(".poly-ghost").getAttribute("d"),
          line: s.draftGroup.querySelector(".poly-draft-line").getAttribute("d"),
          colour: s.draftGroup.style.getPropertyValue("--c") };
        mod.drawHandles(s);
        const nodes = s.handles.children;
        const ready = { classes: nodes.map(klass), title: nodes[0].title };
        s.draft.cursor = [0.8, 0.8];
        mod.drawHandles(s);
        return { idle, one, many, ready, apart: klass(s.handles.children[0]) };
        """,
    )
    assert shown["idle"] == 0
    assert shown["one"] == ["poly-white", "poly-draft-line", "poly-white", "poly-band"]
    assert shown["many"]["paths"][-1] == "poly-ghost"
    assert shown["many"]["ghost"] == "M84 42L80 40"
    assert shown["many"]["line"] == "M80 40L240 40L240 120"
    assert shown["many"]["colour"] == "#ff0000"
    assert shown["ready"]["classes"] == [
        "poly-vertex is-draft is-first is-ready",
        "poly-vertex is-draft",
        "poly-vertex is-draft",
    ]
    assert shown["ready"]["title"] == "ui.shapes.close_here"
    assert shown["apart"] == "poly-vertex is-draft is-first"


@needs_node
def test_the_hud_says_what_the_tool_does_and_counts_the_vertices_being_drawn():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const s = make([tri("a")]);
        const state = () => ({ hidden: s.hud.hidden, text: s.hudText.textContent,
          count: s.hudCount.textContent,
          countHidden: s.hudCount.hidden, close: [s.closeButton.hidden, s.closeButton.disabled] });
        mod.paintHud(s);
        const idle = state();
        s.selectedId = "a"; s.group = new Set(["a"]);
        mod.paintHud(s);
        const edit = state();
        s.tool = "polygon";
        s.selectedId = null; s.group = new Set();
        mod.paintHud(s);
        const start = state();
        s.mode = "cut";
        mod.paintHud(s);
        const cut = state();
        s.mode = "add";
        s.draft = { points: [[0.1, 0.1], [0.2, 0.2]], cursor: null };
        mod.paintHud(s);
        const two = state();
        s.draft.points.push([0.3, 0.1]);
        mod.paintHud(s);
        const three = state();
        s.message = { key: "ui.shapes.needs_three", params: {} };
        mod.paintHud(s);
        return { idle, edit, start, cut, two, three, message: s.hudText.textContent,
          flagged: klass(s.hud) };
        """,
    )
    assert shown["idle"]["hidden"] is True
    assert shown["edit"]["text"] == "ui.shapes.hud.edit"
    assert shown["start"]["text"] == "ui.shapes.hud.start"
    assert shown["cut"]["text"] == "ui.shapes.hud.cut"
    assert shown["start"]["countHidden"] is True
    assert (shown["two"]["text"], shown["two"]["count"]) == ("ui.shapes.hud.drawing", "ui.shapes.points")
    assert shown["two"]["close"] == [False, True]
    assert shown["three"]["close"] == [False, False]
    assert shown["message"] == "ui.shapes.needs_three"
    assert "is-message" in shown["flagged"]


@needs_node
def test_show_snap_places_the_mark_and_hides_it_when_nothing_snaps():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const s = make([]);
        mod.showSnap(s, { point: [0.25, 0.75], kind: "vertex" });
        const on = { hidden: s.snapMark.hidden, left: s.snapMark.style.left, top: s.snapMark.style.top,
          state: s.snapped.kind };
        s.tool = "polygon";
        mod.paintHud(s);
        const hud = s.hudCount.textContent;
        mod.showSnap(s, null);
        return { on, hud, off: s.snapMark.hidden, state: s.snapped };
        """,
    )
    assert shown["on"] == {"hidden": False, "left": "25%", "top": "75%", "state": "vertex"}
    assert shown["hud"] == "ui.shapes.snapped"
    assert shown["off"] is True
    assert shown["state"] is None


@needs_node
def test_every_shape_has_a_chip_the_tiny_one_too_and_it_names_the_class_and_place():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const big = tri("a", { bbox: [0.1, 0.1, 0.5, 0.5] });
        const tiny = tri("t", { class_id: "c2", bbox: [0.5, 0.5, 0.01, 0.01] });
        const s = make([big, tiny]);
        mod.drawChips(s);
        const first = s.chips.children.length;
        const label = s.chips.querySelector(".box-chip");
        const parts = { name: label.querySelector(".box-chip-name").textContent,
          number: label.querySelector(".box-chip-number").textContent, title: label.title };
        const anchor = s.chips.firstChild;
        const place = [anchor.style.left, anchor.style.top, anchor.style.width, anchor.style.height];
        s.selectedId = "t"; s.group = new Set(["t"]);
        mod.drawChips(s);
        const picked = s.chips.children.map(klass);
        return { first, parts, place, picked,
          numbers: s.chips.querySelectorAll(".box-chip-number").map((n) => n.textContent) };
        """,
    )
    assert shown["first"] == 2
    number = "ui.boxes.shapes.number"
    assert shown["parts"] == {"name": "cat", "number": number, "title": f"cat {number}"}
    assert shown["place"] == ["10%", "10%", "50%", "50%"]
    assert shown["picked"] == ["poly-anchor", "poly-anchor is-selected"]
    # the place shows on the selected shape only (the style sheet hides it on the others)
    assert len(shown["numbers"]) == 2


@needs_node
def test_render_paints_everything_and_the_shape_options_follow_the_selection():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const traced = tri("a", { outline: [[[0, 0]]], tolerance: 4 });
        const s = make([traced, tri("b")]);
        mod.render(s);
        const none = { shapes: s.shapesGroup.children.length, chips: s.chips.children.length,
          convert: s.convertButton.hidden, simplify: s.simplifyLabel.hidden, hud: s.hud.hidden };
        s.selectedId = "a"; s.group = new Set(["a"]);
        mod.render(s);
        const traced_ = { convert: s.convertButton.hidden, simplify: s.simplifyLabel.hidden,
          slider: s.simplifySlider.value, value: s.simplifyValue.textContent,
            handles: s.handles.children.length,
          hud: s.hud.hidden };
        s.selectedId = "b"; s.group = new Set(["b"]);
        mod.render(s);
        return { none, traced: traced_, plain: { convert: s.convertButton.hidden,
          simplify: s.simplifyLabel.hidden } };
        """,
    )
    assert shown["none"] == {"shapes": 2, "chips": 2, "convert": True, "simplify": True, "hud": True}
    assert shown["traced"]["convert"] is False
    assert shown["traced"]["simplify"] is False
    assert shown["traced"]["slider"] == "4"
    assert shown["traced"]["value"].endswith(" px")
    assert shown["traced"]["handles"] == 3
    assert shown["traced"]["hud"] is False
    assert shown["plain"] == {"convert": False, "simplify": True}


@needs_node
def test_a_polygon_with_vertices_close_on_screen_gets_the_small_handles():
    shown = dom_run(
        MODULE,
        """
        const ring = (r) => Array.from({ length: 40 }, (_, at) =>
          [0.1 + r * Math.cos(at / 6.4), 0.1 + r * Math.sin(at / 6.4)]);
        const shown = { width: 800, height: 600 };
        const crowded = (rings) => mod.crowdedVertices(rings, shown);
        return [crowded([ring(0.01)]), crowded([ring(0.2)]), crowded([[]]), mod.DENSE_VERTEX_PX];
        """,
    )
    assert shown == [True, False, False, 14]
