from tests.continuous_learning.web.page_helpers import read_static


def test_the_label_queue_slides_over_the_sticky_image_on_a_phone():
    # under 768 px the pinned image covered the filter row of the queue (+ Class, Tags)
    css = read_static("css", "label-responsive.css")
    phone = css[css.index("@media (max-width: 767px)") :]
    assert ".label-queue { order: 3; position: relative; z-index: 6; }" in phone
    assert ".label-stage { position: sticky; inset-block-start: 0; z-index: 5;" in phone
    upward = ".tag-filter-panel { inset-block: auto calc(100% + var(--space-1)); inset-inline: auto 0; }"
    assert ".label-queue " + upward in phone


def test_the_bar_button_has_a_touch_target_and_sits_with_undo_and_redo_on_a_phone():
    responsive = read_static("css", "label-responsive.css")
    assert ".label-toolbar > #label-copy" in read_static("css", "label.css")
    assert ".label-note .btn { min-block-size: var(--hit-min); }" in responsive
    build = read_static("js", "components", "boxes", "box-build.js")
    assert "s.redo.after(buildCopyButton(s), buildCopyPick(s));" in build


def test_the_shapes_editor_lowers_the_picture_floor_so_the_image_bar_fits():
    """Polygons and masks have a row of tools over the picture: their floor is lower, so 1440 x 900 fits."""
    css = read_static("css", "label-responsive.css")
    shapes = ".label-app:has(.label-stage > .poly-options) { --picture-min: max(320px, 52dvh); }"
    assert shapes in css
    assert css.index(".label-app { --picture-min: max(320px, 60dvh); }") < css.index(shapes)
