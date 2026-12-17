from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import STATIC_DIR, needs_node, node_json


@needs_node
def test_the_polygon_tool_closes_on_the_first_vertex_or_a_double_click_and_never_under_three_points():
    expression = (
        "[polygonClick({count: 4, onFirst: true, double: false}),"
        " polygonClick({count: 2, onFirst: true, double: false}),"
        " polygonClick({count: 3, onFirst: false, double: true}),"
        " polygonClick({count: 1, onFirst: false, double: true}),"
        " polygonClick({count: 0, onFirst: false, double: false}), vertexKey(1, 4), readVertexKey('2:7'),"
        ' shapeDrawOrder([{id: "a", kind: "mask", bbox: [0, 0, 0.1, 0.1]}, {id: "b", kind: "polygon",'
        " points: [[0, 0], [1, 0], [1, 1]], holes: []}]).map((item) => item.id)]"
    )
    shown = node_json(
        ("components", "shapes", "polygon-helpers.js"),
        "polygonClick, vertexKey, readVertexKey, shapeDrawOrder",
        expression,
    )
    assert shown == ["close", "short", "close", "add", "add", "1:4", [2, 7], ["b", "a"]]


SHAPES = STATIC_DIR.joinpath("js", "components", "shapes")

SETUP = f"""
globalThis.CSS = {{ escape: (v) => String(v) }};
const {{ createState }} = await import("{SHAPES.joinpath("polygon-state.js").as_uri()}");
const dom = await import("{SHAPES.joinpath("polygon-dom.js").as_uri()}");
const s = createState({{ host: document.createElement("div"), onCommit() {{}}, onSelect() {{}},
  onHover() {{}},
  currentClass: () => null, classOf: () => null, digitOf: () => null, maskUrl: () => null }});
dom.buildSurface(s);
s.surface.rect = {{ left: 0, top: 0, right: 100, bottom: 100, width: 100, height: 100 }};
s.size = {{ width: 100, height: 100 }};
s.shapes = [{{ id: "a", kind: "polygon", class_id: "c", holes: [],
  points: [[0.5, 0.5], [0.9, 0.5], [0.9, 0.9]] }}];
"""


@needs_node
def test_a_new_vertex_snaps_to_a_vertex_of_another_shape_and_ctrl_suspends_the_snap():
    found = dom_run(
        ("components", "shapes", "polygon-edit.js"),
        SETUP
        + """
        const near = [0.503, 0.502];
        return [mod.place(s, near, false), mod.place(s, near, true), mod.place(s, near, false, "a"),
          mod.place(s, [-0.5, 2], true)];
        """,
    )
    assert found[0] == [0.5, 0.5] and found[1] == [0.503, 0.502] and found[2] == [0.503, 0.502]
    assert found[3] == [0, 1]  # kept on the image
