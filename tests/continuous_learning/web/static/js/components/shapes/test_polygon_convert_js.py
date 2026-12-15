from tests.continuous_learning.web.page_helpers import CONVERT_NAMES, needs_node, node_json


@needs_node
def test_a_polygon_becomes_the_pixels_whose_centres_it_holds_and_a_hole_stays_empty():
    expression = (
        "(() => { const grid = { width: 10, height: 10 };"
        " const square = polygonBits({ points: [[0.2, 0.2], [0.6, 0.2], [0.6, 0.6], [0.2, 0.6]] }, grid);"
        " const ring = polygonBits({ points: [[0, 0], [1, 0], [1, 1], [0, 1]],"
        " holes: [[[0.3, 0.3], [0.7, 0.3], [0.7, 0.7], [0.3, 0.7]]] }, grid);"
        " return [[square.x, square.y, square.w, square.h, square.count], ring.count,"
        " polygonBits({ points: [[0.51, 0.51], [0.52, 0.51], [0.52, 0.52]] }, grid)]; })()"
    )
    shown = node_json(("components", "shapes", "polygon-convert.js"), CONVERT_NAMES, expression)
    assert shown == [[2, 2, 4, 4, 16], 100 - 16, None]


@needs_node
def test_simplify_keeps_the_corners_and_drops_the_vertices_inside_the_tolerance():
    expression = (
        "(() => { const edge = [[0, 0], [5, 0.2], [10, 0], [10, 10], [0, 10]];"
        " const tiny = [[0, 0], [1, 0], [0, 1]];"
        " return [simplifyRing(edge, 0.5), simplifyRing(edge, 0), simplifyRing(edge, 0.1).length,"
        " simplifyRing(tiny, 5),"
        " simplifyOutline([[[0, 0], [0.5, 0.01], [1, 0], [1, 1], [0, 1]]], 1,"
        " { width: 100, height: 100 })]; })()"
    )
    shown = node_json(("components", "shapes", "polygon-convert.js"), CONVERT_NAMES, expression)
    assert shown[0] == [[0, 0], [10, 0], [10, 10], [0, 10]]
    assert len(shown[1]) == 5 and shown[2] == 5 and shown[3] == [[0, 0], [1, 0], [0, 1]]
    assert shown[4] == [[[0, 0], [1, 0], [1, 1], [0, 1]]]
