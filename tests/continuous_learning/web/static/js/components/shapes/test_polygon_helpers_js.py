from tests.continuous_learning.web.page_helpers import needs_node, node_json, read_polygon_editor, read_static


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
    editor = read_polygon_editor()
    # the rubber band is solid at 60 %, the first vertex closes, Ctrl suspends the snap, a finger has 44 px
    assert 'svg("path", { class: "poly-band", d: band })' in editor
    assert "place(s, point, event.ctrlKey || event.metaKey)" in editor and "TOUCH_HIT_PX / 2" in editor
    css = read_static("css", "overlays.css")
    assert ".poly-band { stroke: color-mix(in srgb, var(--c) 60%, transparent);" in css
    assert ".poly-ring-selected { stroke: var(--selected-on-canvas);" in css
    assert (
        ".poly-hatch-white { fill: var(--handle-fill); }" in css
        and ".poly-hatch-black { fill: var(--handle-ring); }" in css
    )
