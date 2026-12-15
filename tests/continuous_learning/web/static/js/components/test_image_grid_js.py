from tests.continuous_learning.web.page_helpers import read_data_page, read_static


def test_the_data_page_of_a_segmentation_project_speaks_of_shapes_and_draws_them_in_the_viewer():
    grid = read_static("js", "components", "image-grid.js")
    assert "SHAPE_TYPES.has(s.scope.type)" in grid and "stateText(image, wordsFor(shaped))" in grid
    assert 'icon(shaped ? "polygon" : "box")' in grid
    library = read_data_page()
    # one class for a whole image does not apply to regions: they are labelled in Label
    assert 'q("#selection-label").hidden = selected === 0 || SHAPE_TYPES.has(s.project.type);' in library
    assert "marks: createLabelOverlay({ projectId: project.id, type: project.type," in library
    lightbox = read_static("js", "components", "lightbox.js")
    assert (
        "marks?.show(image);" in lightbox
        and "new ResizeObserver(() => fitMarks(marks, picture)).observe(picture)" in lightbox
    )
    overlay = read_static("js", "components", "label-overlay.js")
    assert "`${path}/masks/${encodeURIComponent(shape.id)}.png`" in overlay
    assert 'fill("evenodd")' in read_static("js", "components", "shape-overlay.js")
    assert ".lightbox-marks { position: relative; pointer-events: none; }" in read_static("css", "data.css")


def test_the_grid_sends_a_list_of_the_scope_as_repeated_keys_and_decorates_its_tiles():
    grid = read_static("js", "components", "image-grid.js")
    assert "[value].flat().map((one) => [key, one])" in grid
    assert "s.decorate?.(cell, image);" in grid
