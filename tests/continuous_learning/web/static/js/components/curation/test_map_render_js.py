from tests.continuous_learning.web.page_helpers import needs_node, node_json, read_static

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


def test_every_cluster_gets_its_number_on_a_plate_above_the_points():
    code = read_static("js", *MODULE)
    numbers = code.index("function drawClusterNumbers(")
    assert "if (points.length < 3)" not in code[numbers : code.index("function outlineOf(")]
    assert "ctx.fillStyle = palette.surface;" in code[numbers:]
    assert code.index("drawPoints(ctx, m, paint, palette);") < code.index(
        "drawClusterNumbers(ctx, m, palette);\n  }\n"
    )
