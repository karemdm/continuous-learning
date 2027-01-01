from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

from continuous_learning.web.pages import STATIC_DIR

SHAPES = STATIC_DIR.joinpath("js", "components", "shapes").as_uri()

# a polygon editor state with the pieces it does not own (brush, click-to-segment, mask layer) stubbed
PRELUDE = """
globalThis.CSS = { escape: (v) => String(v) };
const D = "__SHAPES__";
const { createState } = await import(D + "/polygon-state.js");
const dom = await import(D + "/polygon-dom.js");
const calls = { commits: [], selects: [], said: [], loaded: [] };
const host = document.createElement("div");
document.body.append(host);
const s = createState({
  host,
  onCommit: (list, kind) => calls.commits.push([list, kind]),
  onSelect: (id) => calls.selects.push(id),
  onHover() {},
  announce: (text) => calls.said.push(text),
  currentClass: () => ({ id: "c1", name: "Car", color: "#f00" }),
  classOf: (id) => ({ id, name: "N" + id, color: "#0f0" }),
  digitOf: () => 1,
  maskUrl: (id) => "/m/" + id,
});
dom.buildSurface(s);
dom.buildHud(s);
dom.buildPolygonOptions(s);
const flags = { painting: false, brushOn: false };
s.brush = {
  cancel() { calls.cancelled = (calls.cancelled ?? 0) + 1; }, setTool() {}, painting: () => flags.painting,
  active: () => flags.brushOn, tool: () => "brush", escape: () => false, setZoom() {}, refresh() {},
  setFocus() {},
  hidden: () => null,
};
s.sam = { setTool() {}, active: () => false, escape: () => false, refresh() {} };
s.layer = {
  setImage: (w, h) => { calls.image = [w, h]; },
  load: (shape, url) => calls.loaded.push([shape.id, url]),
  stored: () => null,
  render() {},
};
s.options = document.createElement("div");
const A = {
  ...mod.shapesApi(s), ...mod.editApi(s), ...mod.toolsApi(s), ...mod.pointsApi(s), ...mod.drawApi(s),
};
const poly = (id, points, extra = {}) => ({
  id, kind: "polygon", class_id: "c1", source: "human", points, holes: [], bbox: [0, 0, 1, 1], ...extra,
});
const SQ = [[0.1, 0.1], [0.5, 0.1], [0.5, 0.5], [0.1, 0.5]];
const last = () => calls.commits.at(-1);
""".replace("__SHAPES__", SHAPES)


def run(script: str) -> object:
    return dom_run(("components", "shapes", "polygon-api.js"), PRELUDE + script)


@needs_node
def test_the_image_size_is_kept_at_one_pixel_or_more_and_handed_to_the_layer():
    script = """
    A.setImage(640, 0);
    const first = [s.size, calls.image];
    A.setImage(-5, 480);
    return [first, s.size, calls.cancelled];
    """
    assert run(script) == [[{"width": 640, "height": 1}, [640, 1]], {"width": 1, "height": 480}, 2]


@needs_node
def test_set_boxes_copies_the_shapes_draws_them_and_keeps_only_a_selection_that_still_exists():
    script = """
    const given = [poly("a", SQ), poly("b", [[0.6, 0.6], [0.9, 0.6], [0.9, 0.9]])];
    A.setBoxes(given, ["old"]);
    given[0].points[0][0] = 0.99;
    A.select("a");
    A.setBoxes([poly("a", SQ)]);
    const kept = A.selected()?.id;
    A.setBoxes([poly("z", SQ)]);
    A.setBoxes(given, ["old"]);
    const out = A.boxes();
    out[0].points.length = 0;
    const drawn = s.shapesGroup.children.length;
    return [kept, A.selected(), [...s.taken].sort(), s.shapes[0].points.length, drawn];
    """
    assert run(script) == ["a", None, ["a", "b", "old"], 4, 2]


@needs_node
def test_a_stored_mask_is_read_once_when_it_is_first_shown():
    script = """
    const mask = { id: "m1", kind: "mask", class_id: "c1", source: "human", bbox: [0, 0, 0.5, 0.5] };
    A.setBoxes([mask]);
    A.setBoxes([mask]);
    return calls.loaded;
    """
    assert run(script) == [["m1", "/m/m1"], ["m1", "/m/m1"]]


@needs_node
def test_hiding_shapes_removes_them_from_the_drawing_and_the_hover_is_kept_apart():
    script = """
    A.setBoxes([poly("a", SQ), poly("b", [[0.6, 0.6], [0.9, 0.6], [0.9, 0.9]])]);
    A.setVisibility(new Set(["a"]), null);
    const shown = s.shapesGroup.children.length;
    A.setVisibility(new Set(), "c1");
    A.setHover("b");
    return [shown, s.shapesGroup.children.length, s.hoverId, s.isolatedClass];
    """
    assert run(script) == [1, 2, "b", "c1"]


@needs_node
def test_duplicate_adds_a_shifted_copy_with_a_new_id_and_selects_it_but_copies_no_mask():
    script = """
    const mask = { id: "m1", kind: "mask", class_id: "c1", source: "human", bbox: [0, 0, 0.5, 0.5] };
    A.setBoxes([poly("a", SQ, { source: "model" }), mask]);
    const refused = [A.duplicate("m1"), A.duplicate("none"), calls.commits.length];
    const done = A.duplicate("a");
    const [list, kind] = last();
    const made = list.find((shape) => !["a", "m1"].includes(shape.id));
    return [refused, done, kind, list.length, made.source, made.points[0], s.selectedId === made.id,
      calls.selects];
    """
    result = run(script)
    assert result[0] == [False, False, 0]
    assert result[1:5] == [True, "add", 3, "human"]
    assert [round(v, 4) for v in result[5]] == [0.12, 0.12]
    assert result[6] is True and len(result[7]) == 1


@needs_node
def test_deleting_one_shape_or_all_of_them_commits_and_clears_the_selection():
    script = """
    A.setBoxes([poly("a", SQ), poly("b", [[0.6, 0.6], [0.9, 0.6], [0.9, 0.9]])]);
    A.select("a");
    A.deleteBox("a");
    const afterOne = [last()[0].map((shape) => shape.id), last()[1], s.selectedId];
    const all = A.deleteAll();
    const afterAll = [last()[0].length, last()[1]];
    return [afterOne, all, afterAll, A.deleteAll(), calls.commits.length];
    """
    assert run(script) == [[["b"], "delete", None], True, [0, "delete"], False, 2]


@needs_node
def test_a_flag_is_set_and_cleared_on_a_polygon_and_a_repeat_changes_nothing():
    script = """
    A.setBoxes([poly("a", SQ)]);
    const on = A.setFlag("a", "occluded", true);
    const again = A.setFlag("a", "occluded", true);
    const flagged = last()[0][0].occluded;
    const off = A.setFlag("a", "occluded", false);
    return [on, again, flagged, off, calls.commits.length, A.setFlag("zz", "occluded", true)];
    """
    assert run(script) == [True, False, True, True, 2, False]


@needs_node
def test_a_shape_takes_a_track_and_a_held_one_is_confirmed_or_edited_into_a_keyframe():
    script = """
    const held = { ...poly("b", [[0.6, 0.6], [0.9, 0.6], [0.9, 0.9]]), track: 2, interpolated: true };
    A.setBoxes([poly("a", SQ), held]);
    const given = A.setTrack("a", 3);
    const same = A.setTrack("a", 3);
    const track = last()[0][0].track;
    const confirmedOne = A.confirmFilled("b");
    const mark = last()[0][1].interpolated ?? false;
    const again = A.confirmFilled("b");
    A.setBoxes([{ ...poly("c", SQ), track: 1, interpolated: true }]);
    A.setFlag("c", "occluded", true);
    const untouched = last()[0][0].interpolated ?? false;
    return [given, same, track, confirmedOne, mark, again, untouched, A.setTrack("zz", 1)];
    """
    # a flag is not an edit of the outline
    assert run(script) == [True, False, 3, True, False, False, True, False]


@needs_node
def test_a_class_digit_changes_the_class_of_the_selection_but_not_during_a_stroke():
    script = """
    A.setBoxes([poly("a", SQ)]);
    const none = A.setClassOfSelected("c2");
    A.select("a");
    flags.painting = true;
    const during = A.setClassOfSelected("c2");
    flags.painting = false;
    const same = A.setClassOfSelected("c1");
    const changed = A.setClassOfSelected("c2");
    return [none, during, same, changed, last()[1], last()[0][0].class_id, calls.commits.length];
    """
    assert run(script) == [False, False, False, True, "class", "c2", 1]


@needs_node
def test_walk_goes_round_the_shapes_and_at_edge_tells_when_tab_leaves_the_image():
    script = """
    A.setBoxes([poly("a", SQ), poly("b", SQ), poly("c", SQ)]);
    const ids = [A.walk(1).id, A.walk(1).id, A.walk(1).id, A.walk(1).id, A.walk(-1).id];
    A.select("c");
    const edges = [A.atEdge(1), A.atEdge(-1)];
    A.select("a");
    return [ids, edges, [A.atEdge(1), A.atEdge(-1)]];
    """
    assert run(script) == [["a", "b", "c", "a", "c"], [True, False], [False, True]]


@needs_node
def test_the_tool_change_drops_a_draft_unless_it_is_pan_and_shows_the_options_of_the_tool():
    script = """
    A.setTool("polygon");
    s.draft = { points: [[0.1, 0.1], [0.2, 0.2]], cursor: null };
    A.setTool("pan");
    const kept = s.draft !== null;
    A.setTool("select");
    return [kept, s.draft, A.tool(), s.surface.dataset.tool, s.polygonOptions.hidden];
    """
    assert run(script) == [True, None, "select", "select", False]


@needs_node
def test_nudge_moves_the_whole_polygon_or_only_the_picked_vertices_in_image_pixels():
    script = """
    A.setImage(100, 100);
    A.setBoxes([poly("a", SQ)]);
    const none = A.nudge(5, 0);
    A.select("a");
    A.nudge(10, 20);
    const moved = [last()[1], last()[0][0].points[0]];
    s.picked = new Set(["0:1"]);
    A.nudge(-10, 0);
    return [none, moved, last()[1], last()[0][0].points.slice(0, 2), A.resizeBy()];
    """
    result = run(script)
    assert result[0] is False and result[2] == "point" and result[4] is False
    assert result[1][0] == "move" and [round(v, 4) for v in result[1][1]] == [0.2, 0.3]
    assert [round(v, 4) for v in result[3][0]] == [0.2, 0.3]
    assert [round(v, 4) for v in result[3][1]] == [0.5, 0.3]


@needs_node
def test_nudge_moves_one_selected_mask_by_at_least_a_cell_of_its_grid_as_one_change():
    script = """
    const grid = { width: 10, height: 10 };
    const bits = { grid, x: 2, y: 2, w: 2, h: 1, packed: new Uint8Array([192]), count: 2 };
    A.setImage(1000, 1000);
    const mask = { id: "m", kind: "mask", class_id: "c1", source: "human", bbox: [0.2, 0.2, 0.2, 0.1], bits };
    A.setBoxes([mask]);
    A.select("m");
    const taken = A.nudge(1, 0);
    const [list, kind] = last();
    return [taken, kind, calls.commits.length, list[0].bbox.map((v) => Math.round(v * 100) / 100)];
    """
    assert run(script) == [True, "move", 1, [0.3, 0.2, 0.2, 0.1]]


@needs_node
def test_add_at_centre_makes_a_square_of_the_current_class_in_the_middle_of_the_view():
    script = """
    A.addAtCentre({ x: 0.2, y: 0.2, w: 0.5, h: 0.5 });
    const [list, kind] = last();
    const made = list[0];
    return [kind, made.class_id, made.source, made.points, s.selectedId === made.id, calls.selects.length];
    """
    kind, class_id, source, points, selected, selects = run(script)
    assert (kind, class_id, source, selected, selects) == ("add", "c1", "human", True, 1)
    assert [[round(v, 4) for v in p] for p in points] == [
        [0.4, 0.4],
        [0.5, 0.4],
        [0.5, 0.5],
        [0.4, 0.5],
    ]


@needs_node
def test_delete_selected_removes_picked_vertices_but_keeps_three_on_the_outer_ring():
    script = """
    A.setBoxes([poly("a", SQ)]);
    A.select("a");
    s.picked = new Set(["0:0"]);
    const first = [A.deleteSelected(), last()[1], last()[0][0].points.length, s.picked.size];
    s.picked = new Set(["0:0"]);
    const before = calls.commits.length;
    const refused = [A.deleteSelected(), calls.commits.length === before, calls.said.at(-1),
      s.shapes[0].points.length];
    return [first, refused];
    """
    assert run(script) == [
        [True, "point", 3, 0],
        [True, True, "ui.shapes.needs_three", 3],
    ]


@needs_node
def test_delete_selected_without_picked_vertices_deletes_the_shape_and_without_selection_does_nothing():
    script = """
    A.setBoxes([poly("a", SQ)]);
    const none = A.deleteSelected();
    A.select("a");
    const done = A.deleteSelected();
    return [none, done, last()[1], last()[0].length, s.selectedId, calls.selects.at(-1)];
    """
    assert run(script) == [False, True, "delete", 0, None, None]


@needs_node
def test_a_hole_goes_away_with_its_third_vertex_picked_off():
    script = """
    const hole = [[0.2, 0.2], [0.3, 0.2], [0.3, 0.3]];
    A.setBoxes([poly("a", SQ, { holes: [hole] })]);
    A.select("a");
    s.picked = new Set(["1:0"]);
    A.deleteSelected();
    return [last()[0][0].holes.length, last()[0][0].points.length];
    """
    assert run(script) == [0, 4]


@needs_node
def test_walk_point_picks_vertices_round_all_rings_and_insert_point_adds_one_after_it():
    script = """
    A.setBoxes([poly("a", SQ)]);
    const none = [A.walkPoint(1), A.insertPoint()];
    A.select("a");
    const steps = [A.walkPoint(1), A.walkPoint(1), A.walkPoint(-1), A.walkPoint(-1), A.walkPoint(-1)];
    const picked = A.pickedPoints();
    const added = A.insertPoint();
    const poly0 = last()[0][0];
    return [none, steps, picked, added, last()[1], poly0.points.length, [...s.picked], poly0.points[3]];
    """
    none, steps, picked, added, kind, count, keys, middle = run(script)
    assert none == [None, False]
    assert steps == [
        {"index": 1, "total": 4},
        {"index": 2, "total": 4},
        {"index": 1, "total": 4},
        {"index": 4, "total": 4},
        {"index": 3, "total": 4},
    ]
    assert (picked, added, kind, count) == (1, True, "point", 5)
    assert keys == ["0:3"] and [round(v, 4) for v in middle] == [0.3, 0.5]


@needs_node
def test_a_draft_with_two_points_is_not_closed_and_one_with_three_becomes_a_selected_polygon():
    script = """
    const idle = [A.drawing(), A.closeDraft()];
    s.draft = { points: [[0.1, 0.1], [0.4, 0.1]], cursor: null };
    const short = [A.drawing(), A.closeDraft(), calls.commits.length, calls.said.at(-1), A.drawing()];
    s.draft.points.push([0.4, 0.4]);
    const closed = A.closeDraft();
    const made = last()[0][0];
    return [idle, short, closed, last()[1], made.points.length, s.selectedId === made.id, A.drawing()];
    """
    assert run(script) == [
        [False, False],
        [True, True, 0, "ui.shapes.needs_three", True],
        True,
        "add",
        3,
        True,
        False,
    ]


@needs_node
def test_remove_last_point_shrinks_the_draft_and_ends_it_with_its_last_vertex():
    script = """
    const idle = A.removeLastPoint();
    s.draft = { points: [[0.1, 0.1], [0.4, 0.1]], cursor: null };
    const one = [A.removeLastPoint(), s.draft.points.length];
    const two = [A.removeLastPoint(), s.draft];
    return [idle, one, two];
    """
    assert run(script) == [False, [True, 1], [True, None]]


@needs_node
def test_add_and_cut_modes_switch_by_name_or_by_toggle_and_press_the_matching_button():
    script = """
    const start = A.mode();
    const toggled = A.toggleMode();
    const pressed = [s.addButton.getAttribute("aria-pressed"), s.cutButton.getAttribute("aria-pressed")];
    A.setMode("add");
    return [start, toggled, pressed, A.mode(), A.toggleMode(), A.mode()];
    """
    assert run(script) == ["add", "cut", ["false", "true"], "add", "cut", "cut"]


@needs_node
def test_cancel_stops_a_drag_then_the_draft_then_the_picked_vertices_one_at_a_time():
    script = """
    A.setBoxes([poly("a", SQ)]);
    const base = s.shapes;
    s.shapes = [poly("a", [[0.2, 0.2], [0.6, 0.2], [0.6, 0.6]])];
    s.gesture = { base };
    s.draft = { points: [[0.1, 0.1]], cursor: null };
    s.picked = new Set(["0:0"]);
    const out = [];
    for (let i = 0; i < 4; i += 1) {
      out.push([A.cancel(), s.gesture === null, s.draft === null, s.picked.size, s.shapes[0].points.length]);
    }
    return out;
    """
    assert run(script) == [
        [True, True, False, 1, 4],
        [True, True, True, 1, 4],
        [True, True, True, 0, 4],
        [False, True, True, 0, 4],
    ]


@needs_node
def test_zoom_fill_and_peek_write_their_values_on_the_host():
    script = """
    A.setZoom(2);
    A.setFill(35);
    A.setPeek(true);
    const on = host.classList.contains("is-peek");
    A.setPeek(false);
    return [host.style.getPropertyValue("--zoom"), host.style.getPropertyValue("--box-fill"), s.fillShare,
      on, host.classList.contains("is-peek")];
    """
    assert run(script) == ["2", "35", 0.35, True, False]


@needs_node
def test_several_selected_shapes_move_change_class_and_go_as_one_change_and_the_brush_takes_one():
    script = """
    const mask = { id: "m", kind: "mask", class_id: "c1", source: "human", bbox: [0.6, 0.6, 0.2, 0.2] };
    A.setImage(200, 100);
    A.setBoxes([poly("p1", SQ), poly("p2", SQ.map(([x, y]) => [x + 0.4, y])), mask]);
    A.select("p1");
    A.toggle("p2");
    const two = { ids: A.selectedIds(), told: calls.selects.at(-1), handles: s.handles.children.length };
    A.nudge(2, 0);
    const moved = last()[0].map((shape) => (shape.points ?? [[shape.bbox[0]]])[0][0].toFixed(2));
    A.toggle("m");
    A.setClassOfSelected("c2");
    const classes = last()[0].map((shape) => shape.class_id);
    A.extendTo("p1");
    const range = A.selectedIds();
    A.deleteSelected();
    const gone = { list: last()[0].length, ids: A.selectedIds(), kinds: calls.commits.map((c) => c[1]) };
    A.setBoxes([poly("p1", SQ), poly("p2", SQ)]);
    const all = [A.selectAll(), A.selectedIds()];
    flags.brushOn = true;
    s.brush.hud = () => ({ key: "ui.brush.hud", params: {}, count: "" });
    A.setTool("brush");
    const brush = [A.selectedIds(), A.selectAll(), calls.selects.at(-1)];
    return { two, moved, classes, range, gone, all, brush };
    """
    shown = run(script)
    # several selected show no vertex: the vertices belong to one polygon
    assert shown["two"] == {"ids": ["p1", "p2"], "told": None, "handles": 0}
    assert shown["moved"] == ["0.11", "0.51", "0.60"]  # the mask is not selected
    assert shown["classes"] == ["c2", "c2", "c2"]
    assert shown["range"] == ["p1", "p2", "m"]
    assert shown["gone"] == {"list": 0, "ids": [], "kinds": ["move", "class", "delete"]}
    assert shown["all"] == [True, ["p1", "p2"]]
    assert shown["brush"] == [["p2"], False, "p2"]
