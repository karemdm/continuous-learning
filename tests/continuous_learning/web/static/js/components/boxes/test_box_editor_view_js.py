from tests.continuous_learning.web.page_helpers import needs_node, node_json, read_static


@needs_node
def test_the_frame_of_a_box_is_its_top_left_corner_and_size_in_pixels_of_the_image():
    expression = "framePixels({ width: 640, height: 480 }, { bbox: [0.5, 0.25, 0.2, 0.1] })"
    found = node_json(("components", "boxes", "box-editor-view.js"), "framePixels", expression)
    assert found == {"x": "320", "y": "120", "width": "128", "height": "48"}


def test_the_name_and_the_row_detail_of_a_box_carry_its_position():
    view = read_static("js", "components", "boxes", "box-editor-view.js")
    describe = view[view.index("export function describe(s, box)") :]
    assert "...framePixels(s.size, box)," in describe[: describe.index("\n}")]
    assert 't("ui.boxes.detail", { size: sizeText(s, box), x, y })' in view
    assert "  detailText,\n" in read_static("js", "components", "boxes", "box-editor-api.js")
