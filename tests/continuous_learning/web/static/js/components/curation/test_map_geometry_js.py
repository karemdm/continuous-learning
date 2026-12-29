from tests.continuous_learning.web.page_helpers import needs_node, node_json

MODULE = ("components", "curation", "map-geometry.js")
NAMES = (
    "homeView, fittedView, baseScale, toScreen, toWorld, zoomAt, pointInPolygon, boxPolygon, "
    "pointsInside, convexHull, clusterShapes, simplify, centre, MAX_ZOOM, MIN_ZOOM"
)
SIZE = "{ width: 440, height: 220 }"


def run(expression):
    return node_json(MODULE, NAMES, f"(() => {{ const size = {SIZE}; return {expression}; }})()")


@needs_node
def test_the_map_centre_lands_on_the_canvas_centre_and_up_is_flipped():
    shown = run(
        """({
            home: homeView(),
            centre: toScreen(homeView(), size, 0, 0),
            up: toScreen(homeView(), size, 0, 1)[1] < 110,
            right: toScreen(homeView(), size, 1, 0)[0] > 220,
            scale: baseScale(size),
        })"""
    )
    assert shown["home"] == {"zoom": 1, "x": 0, "y": 0}
    assert shown["centre"] == [220, 110]
    assert shown["up"] is True
    assert shown["right"] is True
    assert abs(shown["scale"] - 100) < 1e-9


@needs_node
def test_a_point_survives_the_trip_to_the_canvas_and_back_under_pan_and_zoom():
    shown = run(
        """(() => {
            const view = { zoom: 3, x: 0.2, y: -0.1 };
            const [px, py] = toScreen(view, size, 0.4, -0.3);
            return toWorld(view, size, px, py);
        })()"""
    )
    assert abs(shown[0] - 0.4) < 1e-9
    assert abs(shown[1] + 0.3) < 1e-9


@needs_node
def test_zooming_keeps_the_point_under_the_pointer_and_stays_within_the_limits():
    shown = run(
        """(() => {
            const view = { zoom: 2, x: 0.1, y: 0.2 };
            const before = toWorld(view, size, 300, 50);
            const next = zoomAt(view, size, 300, 50, 1.5);
            const after = toWorld(next, size, 300, 50);
            return {
              zoom: next.zoom,
              drift: Math.hypot(before[0] - after[0], before[1] - after[1]),
              max: zoomAt(view, size, 0, 0, 1e6).zoom === MAX_ZOOM,
              min: zoomAt(view, size, 0, 0, 1e-6).zoom === MIN_ZOOM,
            };
        })()"""
    )
    assert shown["zoom"] == 3
    assert shown["drift"] < 1e-9
    assert shown["max"] is True
    assert shown["min"] is True


@needs_node
def test_points_inside_a_shape_are_listed_and_a_shape_with_fewer_than_three_corners_holds_none():
    shown = run(
        """(() => {
            const box = boxPolygon([0, 0], [2, 2]);
            const xs = [1, 3, 0.5, -1];
            const ys = [1, 1, 1.5, 1];
            return {
              box,
              inside: pointsInside(xs, ys, box),
              line: pointsInside(xs, ys, [[0, 0], [2, 2]]),
              single: pointInPolygon(1, 1, box),
            };
        })()"""
    )
    assert shown["box"] == [[0, 0], [2, 0], [2, 2], [0, 2]]
    assert shown["inside"] == [0, 2]
    assert shown["line"] == []
    assert shown["single"] is True


@needs_node
def test_the_hull_drops_inner_points_and_short_lists_come_back_sorted():
    shown = run(
        """({
            hull: convexHull([[0, 0], [2, 0], [1, 1], [2, 2], [0, 2], [1, 0]]),
            two: convexHull([[2, 2], [0, 1]]),
            none: convexHull([]),
        })"""
    )
    hull = sorted(map(tuple, shown["hull"]))
    assert hull == [(0, 0), (0, 2), (2, 0), (2, 2)]
    assert shown["two"] == [[0, 1], [2, 2]]
    assert shown["none"] == []


@needs_node
def test_the_clusters_of_a_map_are_grouped_with_their_hull_once_per_map_read():
    shown = run(
        """(() => {
            const data = { cluster: [0, 0, 0, 0, 1], x: [0, 2, 1, 0, 5], y: [0, 0, 1, 2, 5] };
            const first = clusterShapes(data);
            return {
                sizes: [...first].map(([number, shape]) => [number, shape.points.length, shape.hull.length]),
                same: clusterShapes(data) === first,
                again: clusterShapes({ ...data }) === first,
            };
        })()"""
    )
    assert shown["sizes"] == [[0, 4, 3], [1, 1, 1]]  # the inner point is not on the hull
    assert shown["same"] is True and shown["again"] is False  # a new read is worked out again


@needs_node
def test_a_long_outline_is_thinned_evenly_and_a_short_one_is_kept_whole():
    shown = run(
        """(() => {
            const long = Array.from({ length: 480 }, (_, i) => [i, 0]);
            const thin = simplify(long);
            return {
              count: thin.length,
              first: thin[0],
              second: thin[1],
              short: simplify([[0, 0], [1, 1]]),
              custom: simplify(long, 4).map((p) => p[0]),
            };
        })()"""
    )
    assert shown["count"] == 24
    assert shown["first"] == [0, 0]
    assert shown["second"] == [20, 0]
    assert shown["short"] == [[0, 0], [1, 1]]
    assert shown["custom"] == [0, 120, 240, 360]


@needs_node
def test_the_centre_is_the_mean_and_no_points_give_the_origin():
    shown = run("({ mean: centre([[0, 0], [2, 4], [4, 2]]), none: centre([]) })")
    assert shown == {"mean": [2, 2], "none": [0, 0]}


@needs_node
def test_the_map_opens_on_its_points_as_large_as_the_canvas_allows():
    shown = run(
        """(() => {
            const data = { x: [0.1, 0.5, 0.3], y: [-0.2, 0.0, 0.2] };
            const view = fittedView(data, size);
            const corners = [toScreen(view, size, 0.1, 0.2), toScreen(view, size, 0.5, -0.2)];
            const none = fittedView({ x: [], y: [] }, size);
            return { corners, none, one: fittedView({ x: [0], y: [0] }, size).zoom };
        })()"""
    )
    (left, top), (right, bottom) = shown["corners"]
    assert 0 <= left < right <= 440 and 0 <= top < bottom <= 220
    assert bottom - top > 220 * 0.8  # the points fill the height, the side that limits them, less the margin
    assert shown["none"] == {"zoom": 1, "x": 0, "y": 0}
    assert shown["one"] < 40  # a single point is not zoomed in without end
