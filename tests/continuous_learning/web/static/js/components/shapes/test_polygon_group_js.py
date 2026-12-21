# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

SHAPES = """
const poly = (id, x = 0.1) => ({ id, kind: "polygon", points: [[x, 0.1], [x + 0.2, 0.1], [x + 0.2, 0.3]], holes: [[[x + 0.05, 0.15], [x + 0.1, 0.15], [x + 0.1, 0.2]]], bbox: [x, 0.1, 0.2, 0.2] });
const bits = { grid: { width: 10, height: 10 }, x: 5, y: 5, w: 2, h: 1, packed: new Uint8Array([192]), count: 2 };
const mask = (stored) => ({ id: "m", kind: "mask", bbox: [0.5, 0.5, 0.2, 0.1], ...(stored ? {} : { bits }) });
const editor = (stored) => ({ layer: { stored: () => stored }, maskUrl: (id) => `/mask/${id}` });
const r = (v) => Math.round(v * 100) / 100;
"""


@needs_node
def test_moved_group_moves_the_selected_polygons_and_masks_by_one_offset_and_leaves_the_rest():
    shown = dom_run(
        ("components", "shapes", "polygon-group.js"),
        SHAPES
        + """
        const out = mod.movedGroup(editor(), [poly("a"), poly("b"), mask()], new Set(["a", "m"]), 0.1, 0.2);
        return out.map((shape) => [shape.id, (shape.points ?? []).map(([x, y]) => [r(x), r(y)]), (shape.holes ?? []).map((ring) => ring.map(([x, y]) => [r(x), r(y)])), shape.bbox.map(r), shape.bits ? [shape.bits.x, shape.bits.y] : null]);
        """,
    )
    assert shown[0] == [
        "a",
        [[0.2, 0.3], [0.4, 0.3], [0.4, 0.5]],
        [[[0.25, 0.35], [0.3, 0.35], [0.3, 0.4]]],
        [0.2, 0.3, 0.2, 0.2],
        None,
    ]
    assert shown[1][3] == [0.1, 0.1, 0.2, 0.2]
    assert shown[2] == ["m", [], [], [0.6, 0.7, 0.2, 0.1], [6, 7]]


@needs_node
def test_moved_group_stops_the_whole_selection_at_an_edge_and_waits_for_a_mask_without_pixels():
    shown = dom_run(
        ("components", "shapes", "polygon-group.js"),
        SHAPES
        + """
        const list = [poly("a", 0.1), poly("b", 0.4), mask()];
        const left = mod.movedGroup(editor(), list, new Set(["a", "b", "m"]), -0.5, 0);
        const saved = { ...bits, x: 1 };
        const read = mod.movedGroup(editor(saved), [mask(true)], new Set(["m"]), -0.5, 0);
        const unread = [mask(true)];
        return {
          left: left.map((shape) => shape.bbox.map(r)),
          read: [read[0].bits.x, read[0].bbox.map(r)],
          waiting: mod.movedGroup(editor(), unread, new Set(["m"]), 0.1, 0) === unread,
          nothing: mod.movedGroup(editor(), list, new Set(), 0.1, 0) === list,
        };
        """,
    )
    # the leftmost shape reaches the edge; the others keep their places to it
    assert shown["left"] == [[0, 0.1, 0.2, 0.2], [0.3, 0.1, 0.2, 0.2], [0.4, 0.5, 0.2, 0.1]]
    assert shown["read"] == [0, [0, 0.5, 0.2, 0.1]]
    assert shown["waiting"] is True and shown["nothing"] is True


@needs_node
def test_can_move_takes_polygons_and_masks():
    shown = dom_run(
        ("components", "shapes", "polygon-group.js"),
        SHAPES
        + """
        const list = [poly("a"), mask(), { id: "x", kind: "other", bbox: [0, 0, 0.1, 0.1] }];
        return [mod.canMove(list, new Set(["a"])), mod.canMove(list, new Set(["m"])), mod.canMove(list, new Set(["x"]))];
        """,
    )
    assert shown == [True, True, False]
