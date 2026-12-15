from tests.continuous_learning.web.page_helpers import needs_node, node_json


@needs_node
def test_the_geometry_of_polygons_finds_rings_edges_snaps_and_holes():
    square = "[[0.1, 0.1], [0.5, 0.1], [0.5, 0.5], [0.1, 0.5]]"
    hole = "[[0.2, 0.2], [0.3, 0.2], [0.3, 0.3], [0.2, 0.3]]"
    scale = "{width: 1000, height: 1000}"
    expression = (
        f"[ringBounds({square}).map((v) => Math.round(v * 100) / 100),"
        f" Math.round(ringArea({square}) * 100) / 100,"
        f" insideShape({{points: {square}, holes: [{hole}]}}, {{x: 0.25, y: 0.25}}),"
        f" insideShape({{points: {square}, holes: [{hole}]}}, {{x: 0.4, y: 0.4}}),"
        f' shapesUnder([{{id: "big", points: {square}, holes: []}},'
        f' {{id: "small", points: {hole}, holes: []}}], {{x: 0.25, y: 0.25}}),'
        f" nearestEdge({square}, [0.3, 0.105], {scale}).index,"
        f" snapPoint([0.503, 0.104], [{{points: {square}}}], {scale}, 8, false),"
        f" snapPoint([0.3, 0.104], [{{points: {square}}}], {scale}, 8, false),"
        f" snapPoint([0.3, 0.104], [{{points: {square}}}], {scale}, 8, true).kind,"
        f" clampPoint([0.003, 1.2], {scale}, 6), clampPoint([0.5, 0.5], {scale}, 6),"
        f" withVertex({square}, 0, [0.3, 0.1]).length, edgeMiddle({square}, 0),"
        f" moveRings([{square}], 0.9, 0)[0][1][0],"
        f" canCut({{points: {square}, holes: []}}, {hole}),"
        f" canCut({{points: {square}, holes: [{hole}]}}, {hole}),"
        f" canCut({{points: {square}, holes: []}}, [[0.4, 0.4], [0.9, 0.4], [0.9, 0.9]]),"
        f" ringPath([[0, 0], [0.5, 0], [0.5, 0.5]], {{width: 200, height: 100}})]"
    )
    names = (
        "ringBounds, ringArea, insideShape, shapesUnder, nearestEdge, snapPoint, clampPoint, withVertex,"
        " edgeMiddle, moveRings, canCut, ringPath"
    )
    shown = node_json(("components", "shapes", "polygon-geometry.js"), names, expression)
    assert shown == [
        [0.1, 0.1, 0.4, 0.4],
        0.16,
        False,  # inside the hole: not on the polygon
        True,
        ["small", "big"],  # the smallest shape under the pointer first
        0,  # the top edge
        {"point": [0.5, 0.1], "kind": "vertex"},  # within 8 px of a vertex
        None,  # near an edge, but edges do not snap unless asked
        "edge",
        [0, 1],  # on the border within 6 px, and kept on the image
        [0.5, 0.5],
        5,
        [0.3, 0.1],
        1,  # the move stops at the right edge of the image
        True,
        False,  # a hole on another hole
        False,  # a hole that leaves the polygon
        "M0 0L100 0L100 50Z",
    ]
