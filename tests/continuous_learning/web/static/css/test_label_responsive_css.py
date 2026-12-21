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
    assert "#label-copy-split" in read_static("css", "label.css")
    assert ".label-note .btn { min-block-size: var(--hit-min); }" in responsive
    build = read_static("js", "components", "boxes", "box-build.js")
    assert 'el("div", { class: "copy-split", id: "label-copy-split" });' in build
    assert "copy.append(buildCopyButton(s), buildCopyPick(s));" in build


def test_copy_previous_and_its_arrow_read_as_one_control():
    css = read_static("css", "label.css")
    assert ".copy-split { display: inline-flex; }" in css
    assert ".copy-split:not(:has(> :not([hidden]))) { display: none; }" in css
    assert "#label-copy-split, #label-clear) { order: 3; }" in css


def test_the_shapes_editor_lowers_the_picture_floor_so_the_image_bar_fits():
    """Polygons and masks have a row of tools over the picture: their floor is lower, so 1440 x 900 fits."""
    css = read_static("css", "label-responsive.css")
    shapes = ".label-app:has(.label-stage > .poly-options) { --picture-min: max(320px, 52dvh); }"
    assert shapes in css
    assert css.index(".label-app { --picture-min: max(320px, 60dvh); }") < css.index(shapes)


def test_check_labels_lowers_the_picture_floor_so_the_bottom_bar_stays_in_the_window():
    css = read_static("css", "label-responsive.css")
    checking = ".label-app:has(.label-check:not([hidden]))"
    assert checking + " { --picture-min: max(300px, 44dvh); }" in css  # the bar stays in a 1366 x 768 window
    both = checking + ":has(.label-stage > .poly-options) {\n  --picture-min: max(300px, 40dvh);\n}"
    assert both in css
    assert css.index(".label-app:has(.label-stage > .poly-options)") < css.index(checking)


def test_a_phone_folds_the_label_header_and_docks_the_classes_above_the_bottom_bar():
    """Under 768 px the header is one row with a ⋯, and the class buttons stay above the bottom bar."""
    css = read_static("css", "label-responsive.css")
    phone = css[css.index("@media (max-width: 767px)") :]
    assert ".label-head-more { display: none; }" in css[: css.index("@media (max-width: 767px)")]
    assert (
        '.label-head:not([data-head="open"]) > :is(#label-goal, #label-learn, #label-auto) { display: none; }'
        in phone
    )
    assert (
        '.label-app:not([data-head="open"]) :is(.review-order, .label-check-open, .review-learn-first)'
        in phone
    )
    dock = phone[phone.index('.label-app[data-kind="classes"] .label-picker-host {') :]
    assert "position: fixed;" in dock
    assert "inset-block-end: calc(3.5rem + 1px + env(safe-area-inset-bottom, 0px));" in dock


def test_a_phone_folds_the_status_chips_and_issues_so_the_image_comes_first():
    css = read_static("css/label-responsive.css")
    phone = css[css.index("@media (max-width: 767px)") :]
    closed = '.label-app:not([data-head="open"])'
    assert f'{closed} .label-issues-open[aria-pressed="false"],' in phone
    assert f'{closed} .review-statuses:has(> .is-all[aria-pressed="true"]) {{ display: none; }}' in phone


def test_from_900_px_the_classes_and_the_list_of_images_stay_beside_the_image():
    # at 1024 x 768 the classes and the strip of images fell below the image, out of the window
    css = read_static("css", "label-responsive.css")
    block = css[css.index("@media (min-width: 900px) and (max-width: 1099px)") :]
    assert ".label-layout { grid-template-columns: minmax(0, 1fr) 15rem; }" in block
    assert '.label-layout[data-queue="open"] { grid-template-columns: 10rem minmax(0, 1fr) 15rem; }' in block
    filmstrip = "@media (max-width: 899px) {\n  .label-queue { grid-column: 1; grid-row: 2; }"
    assert filmstrip in css
    panel = read_static("css", "label-panel.css")
    assert "@media (min-width: 900px) {\n  .label-classes { contain: size; }" in panel


def test_a_short_phone_window_lets_the_picker_and_the_image_scroll_with_the_page():
    # at 200% zoom (683x400) the pinned image and the fixed class picker left no image in view
    css = read_static("css", "label-responsive.css")
    short = css[css.index("@media (max-width: 767px) and (max-height: 520px)") :]
    assert '.label-app[data-kind="classes"] .label-stage { position: static; }' in short
    assert '.label-app[data-kind="classes"] .label-picker-host { position: static;' in short
