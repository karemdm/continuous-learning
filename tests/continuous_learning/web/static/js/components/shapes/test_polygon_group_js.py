# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node


@needs_node
def test_moved_group_moves_the_selected_polygons_and_leaves_masks_and_the_rest():
    shown = dom_run(
        ("components", "shapes", "polygon-group.js"),
        """
        const poly = (id) => ({ id, kind: "polygon", points: [[0.1, 0.1], [0.3, 0.1], [0.3, 0.3]], holes: [[[0.15, 0.15], [0.2, 0.15], [0.2, 0.2]]], bbox: [0.1, 0.1, 0.2, 0.2] });
        const mask = { id: "m", kind: "mask", bbox: [0.5, 0.5, 0.1, 0.1] };
        const out = mod.movedGroup([poly("a"), poly("b"), mask], new Set(["a", "m"]), 0.1, 0.2);
        const r = (v) => Math.round(v * 100) / 100;
        return out.map((shape) => [shape.id, (shape.points ?? []).map(([x, y]) => [r(x), r(y)]), (shape.holes ?? []).map((ring) => ring.map(([x, y]) => [r(x), r(y)])), shape.bbox.map(r)]);
        """,
    )
    assert shown[0] == [
        "a",
        [[0.2, 0.3], [0.4, 0.3], [0.4, 0.5]],
        [[[0.25, 0.35], [0.3, 0.35], [0.3, 0.4]]],
        [0.2, 0.3, 0.2, 0.2],
    ]
    assert shown[1][3] == [0.1, 0.1, 0.2, 0.2]
    assert shown[2] == ["m", [], [], [0.5, 0.5, 0.1, 0.1]]
