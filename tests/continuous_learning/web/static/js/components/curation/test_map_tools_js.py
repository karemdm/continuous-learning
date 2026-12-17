from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import GEOMETRY, needs_node, node_json

from continuous_learning.web.pages import STATIC_DIR


@needs_node
def test_the_hover_tip_keeps_16_px_from_the_pointer_and_never_covers_it():
    # near the end and bottom edges the tip sat under the pointer
    code = """(() => {
      const size = { width: 400, height: 300 }, tip = { width: 128, height: 150 };
      const out = [];
      for (const px of [0, 30, 199, 201, 380, 400]) {
        for (const py of [0, 20, 149, 151, 290, 300]) {
          const [x, y] = tipPlace(px, py, size, tip);
          const gap = Math.max(x - px, px - (x + tip.width), y - py, py - (y + tip.height));
          out.push([gap, x >= 0 && y >= 0 && x + tip.width <= size.width && y + tip.height <= size.height]);
        }
      }
      return out;
    })()"""
    found = node_json(("components", "curation", "map-tools.js"), "tipPlace", code)
    assert all(gap >= 16 and inside for gap, inside in found)


@needs_node
def test_a_click_off_the_points_picks_a_cluster_only_while_the_clusters_are_shown():
    # hidden, Select picks points only, never a cluster
    geometry = STATIC_DIR.joinpath("js", *GEOMETRY).as_uri()
    code = (
        f'await import("{geometry}").then(({{ homeView, toScreen }}) => {{'
        """
      const xs = [-0.5, -0.4, -0.45, 0.5, 0.6, 0.55], ys = [-0.5, -0.5, -0.4, 0.5, 0.5, 0.6];
      const data = { ids: ["a", "b", "c", "d", "e", "f"], x: xs, y: ys, cluster: [0, 0, 0, 1, 1, 1] };
      const size = { width: 400, height: 400 };
      const [px, py] = toScreen(homeView(), size, -0.45, -0.47);
      return [true, false].map((showClusters) => {
        const picks = [];
        const hooks = { onPick: (...args) => picks.push(args) };
        const m = { data, size, view: homeView(), showClusters, hooks };
        clickAt(m, px, py, false);
        return picks[0];
      });
    })"""
    )
    shown, hidden = node_json(("components", "curation", "map-tools.js"), "clickAt", code)
    assert shown == [[0, 1, 2], False, 0] and hidden == [[], False, -1]


@needs_node
def test_a_double_click_on_the_map_opens_the_picked_cluster_or_else_fits_the_view():
    found = dom_run(
        ("components", "curation", "map-tools.js"),
        """
        const make = (over) => {
          const opened = [];
          const canvas = document.createElement("canvas");
          const m = {
            data: null, tool: "click", focusCluster: 2, showClusters: true, view: { cx: 3, cy: 3, zoom: 5 },
            hooks: { repaint: () => opened.push("repaint") },
            onOpenGroup: (group) => opened.push(group),
            ...over,
          };
          mod.wireTools(m, canvas, new AbortController().signal);
          canvas.dispatchEvent(new Event("dblclick"));
          return { opened, zoom: m.view.zoom };
        };
        return {
          picked: make({}),
          hidden: make({ showClusters: false }),
          none: make({ focusCluster: null }),
          other: make({ tool: "box" }),
        };
        """,
    )
    assert found["picked"] == {"opened": [{"kind": "cluster", "id": 2}], "zoom": 5}
    for name in ("hidden", "none", "other"):
        assert found[name]["opened"] == ["repaint"] and found[name]["zoom"] == 1, name
