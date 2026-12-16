from tests.continuous_learning.web.page_helpers import read_static


def test_outlines_are_read_in_batches_and_drawn_in_the_frame_of_the_picture():
    outlines = read_static("js", "components", "grid", "grid-outlines.js")
    assert "/outlines?ids=${encodeURIComponent(ids)}" in outlines
    assert 'preserveAspectRatio: "xMidYMid meet"' in outlines
    assert "viewBox: `0 0 ${width} ${height}`" in outlines
    assert 'class: item.kind === "mask" ? "outline is-mask" : "outline"' in outlines
    assert "if (!isObjectType(o.type) || !image.boxes)" in outlines


def test_the_switch_is_remembered_per_project_and_starts_on():
    outlines = read_static("js", "components", "grid", "grid-outlines.js")
    assert "return `outlines_${projectId}`;" in outlines
    assert 'readSetting(outlinesKey(projectId), "1") !== "0"' in outlines
    assert "o.grid.classList.toggle(HIDDEN, !o.shown);" in outlines
    css = read_static("css", "label-side.css")
    assert ".hide-outlines .thumb-outlines, .hide-outlines .thumb-marks-boxes { display: none; }" in css


def test_the_data_page_puts_the_switch_before_the_size_control():
    build = read_static("js", "components", "data", "data-build.js")
    assert 'q("#thumb-size").before(s.outlines.button);' in build
    assert "s.outlines?.decorate(cell, image);" in build and "decorateTile(s, cell, image)" in build
    assert "s.outlines.refresh();" in read_static("js", "components", "data", "data-controls.js")
