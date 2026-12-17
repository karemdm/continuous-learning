from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node, node_json

QUERY = ("components", "shapes", "polygon-query.js")


@needs_node
def test_a_row_of_the_shapes_list_gives_the_size_and_its_tooltip_adds_the_points():
    """The points and the size did not fit one line of the side panel: the points went to the tooltip."""
    state = "{size: {width: 1000, height: 500}, layer: {stored: (item) => item.bits}, maskUrl: () => ''}"
    polygon = "{kind: 'polygon', bbox: [0, 0, 0.612, 0.572], points: Array(12).fill([0, 0])}"
    mask = "{kind: 'mask', bbox: [0, 0, 0.5, 0.5]}"
    bits = "{x: 0, y: 0, w: 3, h: 1, packed: new Uint8Array([160])}"
    apart = f"{{kind: 'mask', bbox: [0, 0, 0.5, 0.5], bits: {bits}}}"
    calls = f"sizeText({state}, {polygon}), detailText({state}, {polygon}), detailText({state}, {mask})"
    expression = f"[{calls}, sizeText({state}, {apart})]"
    row, tooltip, masked, pieces = node_json(QUERY, "sizeText, detailText", expression)
    assert "ui.shapes.size.polygon" not in row and "ui.shapes.size.polygon" in tooltip
    assert "ui.shapes.size.polygon" not in masked  # a mask has no points
    assert "ui.shapes.size.pieces" not in masked and "ui.shapes.size.pieces" in pieces  # two regions apart


@needs_node
def test_a_finger_has_a_larger_reach_than_the_mouse():
    found = dom_run(
        QUERY,
        """
        const reach = (matches) => {
          window.matchMedia = () => ({ matches });
          return mod.reach({});
        };
        return [reach(false), reach(true)];
        """,
    )
    assert found[0] < found[1] and found[1] == 22  # half of the 44 px a finger needs
