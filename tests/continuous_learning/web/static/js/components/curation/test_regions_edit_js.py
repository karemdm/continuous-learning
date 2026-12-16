from tests.continuous_learning.web.page_helpers import needs_node, node_json

MODULE = ("components", "curation", "regions-edit.js")
NAMES = "startEditing, moveHandle, shapeOfEditing, hullShape"

MAP = """
const m = { data: { ids: ["a", "b", "c", "d", "e"], x: [0, 4, 4, 0, 2], y: [0, 0, 4, 4, 2] } };
const box = (over = {}) => ({ id: "r1", ids: ["a", "b", "c", "d"], fresh: true,
  shape: { kind: "box", points: [[0, 0], [4, 4]] }, ...over });
"""


def run(expression):
    return node_json(MODULE, NAMES, f"(() => {{ {MAP} return {expression}; }})()")


@needs_node
def test_a_fresh_box_region_is_edited_as_a_box_with_four_corner_handles():
    shown = run("startEditing(box(), m)")
    assert shown == {
        "regionId": "r1",
        "kind": "box",
        "polygon": [[0, 0], [4, 0], [4, 4], [0, 4]],
    }


@needs_node
def test_a_region_on_an_older_layout_is_edited_as_a_lasso_around_its_images():
    shown = run('startEditing(box({ fresh: false, ids: ["a", "b", "e"] }), m)')
    assert shown["kind"] == "lasso"
    assert sorted(map(tuple, shown["polygon"])) == [(0, 0), (2, 2), (4, 0)]


@needs_node
def test_editing_a_long_lasso_keeps_a_copy_with_few_points():
    shown = run(
        """(() => {
            const points = Array.from({ length: 200 }, (_, i) => [i, i % 7]);
            const region = box({ shape: { kind: "lasso", points } });
            const editing = startEditing(region, m);
            editing.polygon[0][0] = 999;
            return { kind: editing.kind, count: editing.polygon.length, saved: points[0][0] };
        })()"""
    )
    assert shown == {"kind": "lasso", "count": 24, "saved": 0}


@needs_node
def test_dragging_a_box_corner_moves_it_and_the_opposite_corner_stays():
    shown = run(
        """(() => {
            const editing = startEditing(box(), m);
            moveHandle(editing, 2, [6, 5]);
            const afterOpposite = editing.polygon.map((p) => [...p]);
            moveHandle(editing, 0, [1, 1]);
            return { afterOpposite, final: editing.polygon };
        })()"""
    )
    assert shown["afterOpposite"] == [[0, 0], [6, 0], [6, 5], [0, 5]]
    assert shown["final"] == [[1, 1], [6, 1], [6, 5], [1, 5]]


@needs_node
def test_dragging_the_other_two_box_corners_keeps_the_opposite_corner_fixed():
    shown = run(
        """(() => {
            const first = startEditing(box(), m);
            moveHandle(first, 1, [7, 2]);
            const second = startEditing(box(), m);
            moveHandle(second, 3, [-1, 9]);
            return { first: first.polygon, second: second.polygon };
        })()"""
    )
    assert shown["first"] == [[0, 2], [7, 2], [7, 4], [0, 4]]
    assert shown["second"] == [[-1, 0], [4, 0], [4, 9], [-1, 9]]


@needs_node
def test_dragging_a_lasso_handle_moves_just_that_point_and_the_shape_to_save_follows():
    shown = run(
        """(() => {
            const editing = { kind: "lasso", polygon: [[0, 0], [1, 0], [1, 1]] };
            moveHandle(editing, 1, [5, 5]);
            const lasso = shapeOfEditing(editing);
            const boxed = shapeOfEditing(startEditing(box(), m));
            return { lasso, boxed };
        })()"""
    )
    assert shown["lasso"] == {"kind": "lasso", "points": [[0, 0], [5, 5], [1, 1]]}
    assert shown["boxed"] == {"kind": "box", "points": [[0, 0], [4, 4]]}


@needs_node
def test_the_hull_shape_wraps_only_the_images_asked_for_and_skips_unknown_ids():
    shown = run('hullShape(m, ["a", "b", "c", "e", "zzz"])')
    assert shown["kind"] == "hull"
    assert sorted(map(tuple, shown["points"])) == [(0, 0), (4, 0), (4, 4)]
