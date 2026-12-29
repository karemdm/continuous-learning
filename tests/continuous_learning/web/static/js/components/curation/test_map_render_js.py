from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node, node_json

MODULE = ("components", "curation", "map-render.js")


@needs_node
def test_a_small_map_draws_larger_dots():
    radii = node_json(MODULE, "dotRadius", "[dotRadius(24), dotRadius(300), dotRadius(5000)]")
    assert radii[0] > radii[1] > radii[2] >= 3


@needs_node
def test_a_cluster_number_sits_inside_a_wide_cluster_and_beside_a_thin_or_tiny_one():
    expression = (
        "[clusterLabelSpot([[0, 0], [100, 0], [100, 80], [0, 80]], 20, 15),"
        " clusterLabelSpot([[0, 0], [200, 4], [100, 2]], 20, 15),"
        " clusterLabelSpot([[50, 60]], 20, 15)]"
    )
    wide, thin, single = node_json(MODULE, "clusterLabelSpot", expression)
    assert wide == {"x": 50, "y": 40}
    assert thin["x"] > 200 and thin["y"] == 2  # right of the points, off the outline
    assert single["x"] > 50 and single["y"] == 60


@needs_node
def test_a_cluster_number_moves_down_while_it_would_cover_another_and_stays_when_the_room_is_free():
    expression = (
        "(() => { const placed = [];"
        " return [freePlate(placed, { x: 100, y: 50 }, 20), freePlate(placed, { x: 104, y: 52 }, 20),"
        " freePlate(placed, { x: 102, y: 49 }, 20), freePlate(placed, { x: 300, y: 50 }, 20)]; })()"
    )
    first, second, third, apart = node_json(MODULE, "freePlate", expression)
    assert first == {"x": 100, "y": 50} and apart == {"x": 300, "y": 50}
    assert second["y"] >= 50 + 15 and third["y"] >= second["y"] + 15  # each below the plates it would cover


DRAW = """
globalThis.getComputedStyle = () => ({ getPropertyValue: () => "#123456" });
const draw = (over = {}) => {
  const log = [];
  const ctx = new Proxy({}, {
    get: (_, name) => (
      name === "measureText" ? () => ({ width: 8 }) : (...args) => log.push([name, ...args])
    ),
    set: () => true,
  });
  const canvas = document.createElement("canvas");
  canvas.getContext = () => ctx;
  const m = {
    canvas,
    size: { width: 400, height: 400 },
    view: { cx: 0, cy: 0, zoom: 1 },
    colorBy: "class",
    classes: [],
    data: {
      ids: ["a", "b", "c", "d", "e"],
      x: [-0.5, -0.4, -0.45, 0.5, 0.0],
      y: [-0.5, -0.5, -0.4, 0.5, 0.0],
      cluster: [0, 0, 0, 1, 2],
      label: [null, null, null, null, null],
      role: ["unlabeled", "taught", "measure", "unlabeled", "unlabeled"],
      task: [null, null, null, null, null],
      group: [null, null, null, null, null],
    },
    regions: [],
    visibleRegions: new Set(),
    selected: new Set(),
    ...over,
  };
  mod.renderMap(m);
  return log;
};
"""


@needs_node
def test_every_cluster_gets_its_number_on_a_plate_above_the_points():
    shown = dom_run(
        MODULE,
        DRAW
        + """
        const log = draw();
        const names = log.map((entry) => entry[0]);
        const numbers = log.filter((entry) => entry[0] === "fillText").map((entry) => entry[1]);
        const lastDot = names.lastIndexOf("arc");
        const firstNumber = names.indexOf("fillText");
        const plates = names.filter((name) => name === "rect").length;
        return { numbers, plates, numbersAfterPoints: firstNumber > lastDot };
        """,
    )
    assert shown == {"numbers": ["1", "2", "3"], "plates": 3, "numbersAfterPoints": True}


@needs_node
def test_with_the_clusters_hidden_the_map_draws_the_points_and_no_hulls_or_numbers():
    shown = dom_run(
        MODULE,
        DRAW
        + """
        const shownLog = draw();
        const hiddenLog = draw({ showClusters: false });
        const count = (log, name) => log.filter((entry) => entry[0] === name).length;
        return {
          dots: [count(shownLog, "arc"), count(hiddenLog, "arc")],
          numbers: [count(shownLog, "fillText"), count(hiddenLog, "fillText")],
          hulls: [count(shownLog, "closePath") > 0, count(hiddenLog, "closePath") > 0],
        };
        """,
    )
    assert shown["dots"][0] == shown["dots"][1] and shown["dots"][1] >= 5
    assert shown["numbers"] == [3, 0]
    assert shown["hulls"] == [True, False]


@needs_node
def test_a_class_map_names_the_images_kept_to_measure_instead_of_saying_they_have_no_class():
    data = (
        "{ids: ['a', 'b', 'c'], label: ['c1', null, null], role: ['taught', 'measure', 'unlabeled'],"
        " task: [null, null, null], group: [null, null, null]}"
    )
    classes = "[{id: 'c1', name: 'Rose', color: '#f00'}]"
    expression = (
        f"colorPoints({data}, 'class', {classes}, {{muted: '#999', brand: '#00f', classes: ['#0f0']}}).legend"
    )
    legend = node_json(MODULE, "colorPoints", expression)
    assert [item["text"] for item in legend] == ["Rose", "ui.curation.role.measure", "ui.curation.map.none"]
    assert [item["hollow"] for item in legend] == [False, True, False]


@needs_node
def test_the_legend_lists_the_classes_in_their_order_then_the_images_kept_to_measure_then_none():
    data = (
        "{ids: ['a', 'b', 'c', 'd'], label: [null, null, 'c2', 'c1'],"
        " role: ['unlabeled', 'measure', 'taught', 'taught'],"
        " task: [null, null, null, null], group: [null, null, null, null]}"
    )
    classes = "[{id: 'c1', name: 'Rose', color: '#f00'}, {id: 'c2', name: 'Tulip', color: '#0f0'}]"
    palette = "{muted: '#999', brand: '#00f', classes: ['#0f0']}"
    legend = node_json(MODULE, "colorPoints", f"colorPoints({data}, 'class', {classes}, {palette}).legend")
    assert [item["text"] for item in legend] == [
        "Rose",
        "Tulip",
        "ui.curation.role.measure",
        "ui.curation.map.none",
    ]


@needs_node
def test_a_task_map_adds_one_ring_to_the_legend_for_the_images_kept_to_measure():
    data = "{ids: ['a', 'b'], label: ['c1', null], role: ['taught', 'measure'], task: [1, 1], group: [0, 0]}"
    palette = "{muted: '#999', brand: '#00f', classes: ['#0f0']}"
    expression = f"colorPoints({data}, 'task', [], {palette}).legend"
    legend = node_json(MODULE, "colorPoints", expression)
    assert [(item["text"], item["hollow"]) for item in legend] == [
        ("ui.curation.map.task", False),
        ("ui.curation.role.measure", True),
    ]


@needs_node
def test_a_copies_map_names_the_images_without_copies_not_without_a_class():
    data = "{ids: ['a','b'], label: ['c', 'c'], role: ['taught', 'taught'], task: [1, 1], group: ['g', null]}"
    palette = "{muted: '#999', brand: '#00f', classes: ['#0f0']}"
    legend = node_json(MODULE, "colorPoints", f"colorPoints({data}, 'group', [], {palette}).legend")
    assert [item["text"] for item in legend] == ["ui.curation.map.copies", "ui.curation.map.no_copies"]


@needs_node
def test_the_points_are_drawn_one_path_per_colour_and_points_off_the_canvas_are_skipped():
    shown = dom_run(
        MODULE,
        DRAW
        + """
        const count = (log, name) => log.filter((entry) => entry[0] === name).length;
        const plain = draw({ showClusters: false });
        const zoomed = draw({ showClusters: false, view: { x: 0.45, y: 0.45, zoom: 8 } });
        const picked = draw({ showClusters: false, selected: new Set(["a", "d"]) });
        return {
          arcs: [count(plain, "arc"), count(zoomed, "arc")],
          fills: count(plain, "fill"),
          ringStrokes: count(picked, "stroke") - count(plain, "stroke"),
        };
        """,
    )
    assert shown["arcs"][0] == 5 and shown["arcs"][1] < 5  # zoomed in, the far points are not drawn
    assert shown["fills"] <= 3  # one fill per colour group: taught, measure and unlabeled
    assert shown["ringStrokes"] == 1  # both selection rings in one stroke
