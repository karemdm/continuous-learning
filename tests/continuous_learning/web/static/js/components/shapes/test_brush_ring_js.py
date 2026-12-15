from tests.continuous_learning.web.page_helpers import needs_node, node_json, read_static

STATE = (
    "const state = (smooth, smoothed, cursor, moved = true) => ({ smooth, cursor,"
    " stroke: { moved, smoothed }, layer: { grid: () => ({ width: 100, height: 100 }) },"
    " host: { scale: () => ({ width: 500, height: 500 }) } });"
)


@needs_node
def test_a_smoothed_stroke_shows_where_it_paints_while_it_trails_the_pointer():
    expression = (
        f"(() => {{ {STATE}"
        " return [trailingPoint(state(3, [20, 40], [0.3, 0.4])),"
        " trailingPoint(state(0, [20, 40], [0.3, 0.4])),"
        " trailingPoint(state(3, [30, 40], [0.301, 0.4])),"
        " trailingPoint(state(3, [20, 40], [0.3, 0.4], false))]; })()"
    )
    found = node_json(("components", "shapes", "brush-ring.js"), "trailingPoint", expression)
    # 10 % of a 500 px image behind the pointer: the ring goes there; level 0, under 2 px or no move yet: none
    assert found == [[0.2, 0.4], None, None, None]


def test_the_ring_sits_on_the_trailing_point_and_a_line_joins_it_to_the_pointer():
    ring = read_static("js", "components", "shapes", "brush-ring.js")
    assert "const at = trailing ?? s.cursor;" in ring and "placeString(s, trailing);" in ring
    dom = read_static("js", "components", "shapes", "brush-dom.js")
    assert '"vector-effect": "non-scaling-stroke"' in dom
    css = read_static("css", "overlays.css")
    assert ".brush-string-line {" in css


def test_fill_holes_is_one_change_of_the_history():
    stroke = read_static("js", "components", "shapes", "brush-stroke.js")
    fill = stroke[stroke.index("export function fillHolesOfTarget") : stroke.index("export function fillAt")]
    assert fill.count("s.host.commit(") == 1 and '"fill", target.id);' in fill
