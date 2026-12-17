from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node, node_json

MODULE = ("components", "shapes", "brush-ring.js")

STATE = (
    "const state = (smooth, smoothed, cursor, moved = true) => ({ smooth, cursor,"
    " stroke: { moved, smoothed }, layer: { grid: () => ({ width: 100, height: 100 }) },"
    " host: { scale: () => ({ width: 500, height: 500 }) } });"
)

SETUP = """
const make = () => {
  const div = () => document.createElement("div");
  const line = div();
  return {
    showRing: true, cursor: [0.3, 0.4], tool: "brush", size: 20, smooth: 3, stroke: null,
    ring: div(), leader: div(), string: div(), stringLine: line,
    layer: { grid: () => ({ width: 100, height: 100 }) },
    host: {
      scale: () => ({ width: 500, height: 500 }), image: () => ({ width: 500, height: 500 }),
      currentClass: () => ({ id: "c" }), classOf: () => ({ color: "#ff0000" }),
    },
  };
};
"""


@needs_node
def test_a_smoothed_stroke_shows_where_it_paints_while_it_trails_the_pointer():
    expression = (
        f"(() => {{ {STATE}"
        " return [trailingPoint(state(3, [20, 40], [0.3, 0.4])),"
        " trailingPoint(state(0, [20, 40], [0.3, 0.4])),"
        " trailingPoint(state(3, [30, 40], [0.301, 0.4])),"
        " trailingPoint(state(3, [20, 40], [0.3, 0.4], false))]; })()"
    )
    found = node_json(MODULE, "trailingPoint", expression)
    # 10 % of a 500 px image behind the pointer: the ring goes there; level 0, under 2 px or no move yet: none
    assert found == [[0.2, 0.4], None, None, None]


@needs_node
def test_the_ring_sits_on_the_trailing_point_and_a_line_joins_it_to_the_pointer():
    found = dom_run(
        MODULE,
        SETUP
        + """
        const trailing = make();
        trailing.stroke = { moved: true, smoothed: [20, 40], mode: "brush" };
        mod.placeRing(trailing);
        const plain = make();
        mod.placeRing(plain);
        return {
          trailing: [trailing.ring.style.left, trailing.ring.style.top, trailing.string.style.display,
            trailing.stringLine.getAttribute("x1"), trailing.stringLine.getAttribute("x2")],
          plain: [plain.ring.style.left, plain.ring.style.top, plain.string.style.display],
          width: plain.ring.style.width,
        };
        """,
    )
    assert found["trailing"] == ["20%", "40%", "", "0.2", "0.3"]
    assert found["plain"] == ["30%", "40%", "none"] and found["width"] == "4%"


@needs_node
def test_the_ring_is_hidden_without_a_pointer_or_with_another_tool():
    found = dom_run(
        MODULE,
        SETUP
        + """
        const out = [];
        for (const change of [{}, { cursor: null }, { tool: "select" }, { showRing: false }]) {
          const s = Object.assign(make(), change);
          mod.placeRing(s);
          out.push(s.ring.hidden);
        }
        return out;
        """,
    )
    assert found == [False, True, True, True]
