from tests.continuous_learning.web.page_helpers import read_data_page, read_static


def test_the_image_viewer_is_a_named_modal_dialog_that_says_what_the_image_is():
    lightbox = read_static("js", "components", "lightbox.js")
    assert 'role: "dialog", "aria-modal": "true", "aria-labelledby": "lightbox-title"' in lightbox
    assert '"aria-describedby": "lightbox-meta"' in lightbox and "describe(image)," in lightbox
    grid = read_static("js", "components", "grid", "grid-cells.js")
    assert "export function describeImage(image, classes, shaped)" in grid
    library = read_data_page()
    assert "describe: (image) => describeImage(image," in library


def test_the_viewer_keeps_the_arrow_keys_for_its_text_boxes():
    lightbox = read_static("js", "components", "lightbox.js")
    assert "extra?.element" in lightbox and "extra?.show(image)" in lightbox
    assert 'event.target.closest("input, textarea")' in lightbox
