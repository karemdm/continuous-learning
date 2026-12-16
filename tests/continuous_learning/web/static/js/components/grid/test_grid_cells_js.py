from tests.continuous_learning.web.page_helpers import read_static


def test_a_tile_speaks_of_shapes_for_segmentation_and_a_placeholder_keeps_the_place_of_an_image_not_read():
    cells = read_static("js", "components", "grid", "grid-cells.js")
    assert "stateText(image, wordsFor(shaped))" in cells
    assert 'class: "thumb-marks-boxes", "aria-hidden": "true", text: String(boxes)' in cells
    assert "export function describeImage(image, classes, shaped)" in cells
    assert (
        '{ class: "thumb is-pending", role: "option", "aria-selected": "false", "aria-busy": "true"' in cells
    )
    assert ".thumb.is-pending {" in read_static("css", "data.css")
