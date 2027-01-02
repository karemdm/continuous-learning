import re

from tests.continuous_learning.web.page_helpers import (
    css_rules,
    picture_floor,
    read_box_screen,
    read_component,
    read_label_css,
    read_label_screen,
    read_polygon_editor,
    read_static,
)

from continuous_learning.web.pages import STATIC_DIR


def test_the_label_view_has_the_three_panels_the_progress_and_the_tools(client):
    page = client.get("/").text
    assert 'id="view-label"' in page
    for marker in (
        'id="label-progress"',
        'id="label-queue"',
        'id="label-filters"',
        'id="label-canvas"',
        'id="label-picker-host"',
        'id="label-current"',
        'id="label-save"',
        'id="label-auto"',
        'id="label-advance"',
        'id="label-undo"',
        'id="label-clear"',
    ):
        assert marker in page, marker
    # the three panels are landmarks with a name; the save state is announced
    assert page.count('class="label-queue"') == 1 and page.count('class="label-classes"') == 1
    assert page.count('id="label-auto"') == 1  # the auto-learn bar; the advance checkbox has its own id
    # and its own class: the rules of the auto-learn bar never reach the checkbox, nor the other way round
    assert 'class="label-auto"' in page and 'class="check label-advance-row"' in page
    assert ".label-advance-row { margin-block-start" in read_label_css()
    # the save state is announced, and hidden until an image is on screen (never "Saved" while loading)
    assert re.search(r'id="label-save" role="status" data-state="saved" hidden', page)
    assert "/static/css/label.css" in page


def test_the_label_stylesheet_fits_the_window_and_gives_the_phone_half_the_screen():
    css = read_label_css()
    assert "body[data-workspace] .shell { block-size: 100vh; block-size: 100dvh;" in css
    # the page scrolls only when the rows around the picture do not fit, never sideways
    assert "min-block-size: 0; overflow-x: hidden; overflow-x: clip; overflow-y: auto; }" in css
    # phones: image 45 to 49% of the height
    assert re.search(r"grid-template-rows: auto auto auto 4[5-9]dvh auto", css)
    assert '.label-layout[data-queue="open"]' in css
    screen = read_label_screen()
    assert 'document.body.dataset.workspace = "label"' in screen
    assert "delete document.body.dataset.workspace" in screen


def test_below_900_px_the_tabs_go_under_the_image_and_the_page_scrolls_so_the_canvas_keeps_a_floor():
    css = read_label_css()
    block = css[css.index("/* 768 to 899 (a tablet") : css.index("/* 900 to 1099")]
    assert "(min-width: 768px) and (max-width: 899px)" in block
    assert "(min-height: 760px)" not in block  # upright or sideways, the same stacked layout
    assert "grid-template-columns: minmax(0, 1fr); grid-template-rows: auto auto auto;" in block
    assert ".label-classes { grid-column: 1; grid-row: 3;" in css
    panel = read_static("css", "label-panel.css")
    stacked = panel[panel.index("@media (min-width: 768px) and (max-width: 899px)") :]
    assert "block-size" not in stacked.split("}")[0]  # as tall as its content: the list keeps its rows
    assert ".label-classes :is(.picker-scroll, .shape-list, .label-info) {" in stacked
    assert "flex: 0 1 auto; max-block-size: 40dvh; }" in stacked
    assert (
        "body[data-workspace] .page { overflow-y: auto; }" in block
    )  # the page scrolls, the image is not squeezed
    assert (
        ".label-work { min-block-size: var(--picture-min); contain: size; }" in css
    )  # the floor of every width from 768 px


def test_a_suggestion_chip_keeps_the_class_name_and_shows_the_level_word_only_in_a_wide_cell():
    css = read_label_css()
    assert ".suggest-chip.is-mini .suggest-name { flex: 1 1 auto; }" in css
    assert ".suggest-chip.is-mini .suggest-word { display: none; }" in css
    assert "@container (min-width: 11rem) { .suggest-chip.is-mini .suggest-word { display: inline; } }" in css
    assert "container-type: inline-size;" in read_static("css", "data.css")  # the cell is the container
    chip = read_static("js", "components", "provenance-chip.js")
    assert (
        'role: "img", "aria-label": said' in chip
        and "const said = suggestionText(item, level, rejected, anomaly)" in chip
    )  # without the word the name is still said


def test_a_phone_answers_a_suggestion_in_a_bar_under_the_image_with_short_labels():
    css = read_label_css()
    phone = css[css.index("/* the answers are in the flow, in the row under the image") :]
    phone = phone[: phone.index("\n@media (max-width: 479px)")]
    # in the flow (row 4 of the stage), sticky above the bottom bar until it is in place under the image
    assert ".label-stage-top > .label-current:has(.answer-buttons) { grid-row: 5;" in phone
    assert "position: sticky; inset-block-end: calc(3.5rem" in phone
    assert "grid-template-columns: 4fr 3fr 3fr" in phone  # Accept 40 %
    # a long answer wraps inside its button: with nowrap it ran over the next one
    assert ".answer-buttons .btn { min-block-size: 44px; min-inline-size: 0; white-space: normal;" in phone
    assert "grid-template-rows: auto auto auto 46dvh auto auto auto" in css
    assert ".label-toolbar { grid-row: 6;" in css
    assert "@media (max-width: 479px) {\n  .answer-long { display: none; }" in css
    screen = read_label_screen()
    assert '"ui.review.pick_short"' in screen and '"ui.review.pick_class_short"' in screen


def test_the_label_side_panel_has_a_splitter_and_the_rail_is_icon_only(client):
    page = client.get("/").text
    assert 'id="label-splitter"' in page
    css = read_label_css()
    assert "--side-w: 280px" in css and ".label-splitter" in css
    assert "tool-caption" not in read_static("js", "components", "label", "label-tools.js")  # icon only
    assert "mountSplitter(" in read_static("js", "pages", "label.js")


def test_a_drawing_tool_never_shows_the_zoom_cursor_and_only_pan_shows_the_hand():
    css = read_static("css", "label.css")
    assert ".canvas[data-tool] { cursor: default; }" in css
    tool = ".canvas[data-tool] { cursor: default; }"
    assert css.index(".canvas.is-zoomed { cursor: grab; }") < css.index(tool)
    assert '.canvas[data-tool="pan"] { cursor: grab; }' in css
    assert 'data-tool="pan"' not in read_static("css", "label-panel.css")


def test_the_suggestion_chip_is_shown_once_in_the_answer_bar_never_over_the_image():
    css = read_label_css()
    suggestion = read_static("js", "components", "label", "label-suggestion.js")
    assert "suggest-overlay" not in css and "suggest-overlay" not in suggestion
    assert "suggestionChip" not in suggestion and "createSuggestionOutline" in suggestion
    screen = read_label_screen()
    assert screen.count("suggestionChip(") == 1  # the strip of the answer bar
    phone = css[css.index("@media (max-width: 767px)") :]
    assert ".label-current { flex-wrap: wrap;" in phone and ".current-chip { flex: 0 1 auto;" in phone
    projects = (STATIC_DIR / "css" / "projects.css").read_text(encoding="utf-8")
    assert ".metrics .metric-value { font-size: var(--text-xl); white-space: nowrap; }" in projects


def test_the_label_queue_panel_scrolls_inside_itself_and_its_filters_fit():
    css = read_label_css()
    assert "grid-template-rows: minmax(0, 1fr);" in css  # the workspace row is as tall as the window leaves
    assert "#label-queue { flex: 1; min-block-size: 0;" in css  # the host of the list may shrink
    assert "scrollbar-width: thin;" in css and "grid-auto-rows: max-content;" in css
    assert ".label-queue .segmented { flex-wrap: wrap; inline-size: 100%; }" in css


def test_the_bottom_bar_of_boxes_fits_one_row_at_1920_px_and_keeps_the_text_of_mark_complete(client):
    css = read_label_css()
    # a bar under 1200 px (1920 px with both panels open): icon-only buttons, Mark complete keeps its text
    assert "@container (max-width: 1199px) {" in css
    hidden_span = ".label-toolbar .btn:not(.btn-icon):not(.label-complete):not(.label-fill) span"
    assert hidden_span in css
    # under 768 px the phone rule still hides the text of the secondary buttons (three widths covered)
    assert "@media (max-width: 767px) {" in css
    assert css.count(hidden_span) == 2
    # one row while it fits, a wrap instead of a cut button, one word on Complete at every width
    assert ".label-toolbar { flex-wrap: nowrap; }" not in css
    assert ".label-toolbar > .label-complete { margin-inline-start: auto; }" in css
    assert ".label-short" not in css and ".label-long" not in css
    page = client.get("/").text
    assert 'class="btn btn-ghost btn-icon" id="label-full"' in page
    # the icon-only buttons keep a title
    assert 'data-i18n-title="ui.label.undo_hint"' in page and 'data-i18n-title="ui.label.clear_hint"' in page
    box = read_box_screen()
    assert 's.redo.title = s.say("ui.boxes.redo_hint");' in box
    assert 'class: "btn btn-secondary label-complete"' in box
    # the fill step stays visible next to the Layers icon, with the word that says it is not the zoom
    assert 's.say("ui.boxes.fill", { value: formatNumber(s.fill) })' in box
    # the toasts of the screen go over the side panel, and they are one sentence with no "Done" word in front
    assert 'anchorToasts(s.q(".label-toolbar"), s.signal, s.q(".label-classes"))' in box
    assert "plain: true" in box
    assert "inset-block-end: var(--toast-bottom" in read_static("css", "app.css")
    # "Delete all boxes (N)" is in the head of the Shapes tab; it asks first and a toast undoes it
    assert (
        "onDeleteAll: () => removeAllBoxes(s)" in box
        and "s.editor.deleteAll()" in box
        and "openDialog({" in box
    )


def test_the_strip_over_the_image_keeps_one_height_and_one_line():
    css = read_label_css()
    assert "block-size: 36px; min-block-size: 36px; flex-wrap: nowrap; container-type: inline-size;" in css
    assert (
        "@container (max-width: 900px) {\n  .current-how { display: none; }" in css
        and ".current-how.current-editing, .current-how.current-selected { display: inline; }" in css
    )
    # the class of the next box sits in a flex row with a gap beside its words, at every width
    new_box_class = (
        "\n.current-how.current-new { display: inline-flex; align-items: center; gap: var(--space-1_5); }"
    )
    assert new_box_class in css
    # a narrow strip gives a hint two smaller lines, not an ellipsis after a few words; the class stays whole
    assert "-webkit-line-clamp: 2;\n      white-space: normal; font-size: var(--text-sm);" in css
    assert ".label-current .current-chip { flex: none; max-inline-size: 10rem; }" in css
    assert ".label-nothing" not in css  # Mark complete is the one button for an image with nothing to find
    box = read_box_screen()
    # the how-to stops once the first box of the project is drawn
    assert "hintKey: `box_hint_${project.id}`" in box and "writeSetting(s.hintKey" in box
    assert "label-nothing" not in box


def test_the_right_panel_of_boxes_starts_at_the_top_and_keeps_its_row_actions_quiet():
    css = read_label_css()
    # the Classes list sits under the search field (models.css makes a .picker a grid that stretches row one)
    assert ".label-classes .picker { display: flex; align-content: start; }" in css
    # the eye and the action buttons show on hover, focus and the selected row; always on a touch screen
    assert ".shape-eye, .shape-actions { opacity: 0; }" in css
    assert ".shape-row:focus-within .shape-eye" in css and "@media (pointer: coarse)" in css
    assert "grid-template-columns: 24px auto minmax(0, 1fr) 14px;" in css
    # the Reject button of a suggestion has room of its own: it never covers the level word
    assert ".shape-row.is-suggestion { padding-inline-end: calc(24px + 2 * var(--space-1)); }" in css
    shapes = read_static("js", "components", "shapes", "shape-list.js")
    assert 'class: "btn btn-ghost btn-icon shape-eye"' in shapes and "createMenu" not in shapes
    assert "toggleEye(s, box, event.shiftKey, guess)" in shapes and "onVisibility" in shapes
    screen = read_box_screen()
    assert "count: () => s.shapes.total()" in screen  # "Shapes 45" in the tab: boxes and suggestions
    assert "s.shapes.resetView()" in screen  # the next image shows every box
    tabs = read_static("js", "components", "label", "label-tabs.js")
    assert 'class: "count"' in tabs  # the same count badge as the tabs of Data
    css = read_label_css()
    assert ".label-tabs .tabs { flex: none; flex-wrap: wrap; gap: 0; }" in css
    assert ".label-tabs .tab { gap: var(--space-1); padding-inline: var(--space-1_5); }" in css
    assert "white-space: nowrap;" in css
    editor = read_component("box-editor.js")
    assert "hiddenIds.has(box.id)" in editor and "isolatedClass" in editor


def test_the_queue_toolbar_is_one_row_from_1280_px_and_the_order_explanation_waits_for_the_button():
    css = read_label_css()
    wide = css[css.index("@media (min-width: 1280px)") :].split("\n}\n")[0]
    assert ".review-row-upper" in wide and "display: contents" in wide
    assert ".review-end { order: 2; }" in wide
    # in Label the end closes the row of the levels: they wrap as one row, the end at its right
    assert ".review-row-lower:has(> .review-end) { flex: 1 1 auto; }" in wide
    # in Data, Show everything ends the first row in every view: the levels start the next one
    assert "#data-filters .review-end { order: 0; }" in wide
    assert "#data-filters .review-row-lower { flex-basis: 100%; }" in wide
    # Show everything is on screen at every width from 768 px, in Label as in Data
    # (never hidden by a narrow row)
    narrow = css[css.index("@container review (max-width: 1299px)") :].split("\n}\n")[0]
    assert "review-everything" not in narrow
    # one look for every level
    assert "border-style: dashed" not in css[css.index(".chip-level {") :].split("\n")[0]
    # the levels and Accept the Likely stay one block, so the button never wraps alone
    assert ".review-row-upper { display: contents; }" in wide and ".review-row-lower { order: 1; }" in wide
    assert "display: contents" not in wide[wide.index(".review-row-lower") :].split("\n")[0]
    # a row below 1800 px drops the icons of the levels and the word Order: pt keeps Check labels on the row
    lean = css[css.index("@container review (max-width: 1799px)") :].split("\n}\n")[0]
    assert ".chip-level .suggest-icon" in lean and ".review-order-label" in lean
    script = read_static("js", "components", "review", "review-filter.js")
    assert "createPopover" in script and "review-order-help" in script


def test_label_fits_a_1440_by_900_window_with_its_rows_compacted():
    """The headers of Label took rows above the image: a segmentation image scrolled at 1440 x 900."""
    css = read_label_css()
    # the header is one row: Keyboard shortcuts is an icon up to 1599 px
    assert "@media (min-width: 768px) and (max-width: 1599px) {" in css
    assert ".label-progress { flex: 1 1 auto; min-inline-size: min-content; }" in css
    # the explanation of the orders floats under the "?", never a row of the filter
    script = read_static("js", "components", "review", "review-filter.js")
    assert '"muted popover-panel review-order-help"' in script and "toggleOrderHelp" not in script
    assert "s.orderInfo, s.orderHelp);" in script and "s.statusNote, s.orderHelp" not in script
    # its right edge on the "?", so at 1024 px it never runs past the right of the window
    assert ".review-order-help { inset-inline: auto 0;" in css
    # the line of a newer version shares the row of the filter and ends in an ellipsis
    assert ".review-source-text { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }" in css
    # the slider of the suggestions stays one row in a narrow stage; the bar has no level toggles
    narrow = css[css.index("@container threshold (max-width: 759px)") :].split("\n}\n")[0]
    assert ".threshold-end { position: absolute;" in narrow
    assert ".threshold-why.is-reason { position: absolute;" in narrow  # the "?" holds the whole reason
    # one row from a 1024 px window
    assert "@media (min-width: 768px) {\n  .box-threshold { display: flex;" in css
    assert ".threshold-level" not in css
    # Undo and Redo are arrows at every width, so Complete keeps the row at 1920 px with the side panel
    assert ".label-toolbar .btn:where(#label-undo, #label-redo) span { position: absolute;" in css
    # the bar of the image keeps one row in a narrow stage, Complete too (1280 px with the queue and the side
    # panel): the zoom buttons and Full screen give way to their keys, the fill to its icon
    short_bar = css[css.index("@container (max-width: 759px)") :].split("\n  }\n")[0]
    hidden = "#label-zoom, #label-zoom-out, #label-zoom-in, #label-full) { display: none; }"
    assert hidden in short_bar and "#label-fit" not in short_bar
    assert ".label-toolbar .label-fill > .label-fill-value { display: none; }" in short_bar
    bar = css[css.index("@container (max-width: 699px)") :].split("\n  }\n")[0]
    assert ".label-toolbar #label-copy-pick { inline-size: 1.25rem;" in bar  # also with Copy previous split
    assert ".label-toolbar .label-complete > .icon { display: none; }" in bar  # on the row at 1024 px
    # Complete keeps its word on the one row from 1024 px: the fill gives way to its icon and value
    narrow_bar = css[css.index("@container (max-width: 899px)") :].split("\n  }\n")[0]
    assert ".label-toolbar .label-fill-value { display: inline; }" in narrow_bar
    assert ".label-complete span" not in css
    assert 'el("span", { class: "label-fill-value", "aria-hidden": "true" })' in read_box_screen()
    wide = css[css.index("@media (min-width: 1100px) {") :].split("\n}\n")[0]
    assert ".label-stage { gap: var(--space-1_5); }" in wide
    # the name line and the state strip share one row on a wide stage; a phone keeps its grid
    page = (STATIC_DIR.parent / "templates" / "index.html").read_text(encoding="utf-8")
    assert '<div class="label-stage-top">' in page
    assert "@container stage-top (min-width: 560px) {" in css
    assert ".label-stage-top { display: contents; }" in css
    assert ".label-stage > *, .label-stage-top > * { grid-column: 1; }" in css
    # a shape screen with a geometry warning: the tool options join the name line, the warning takes the next
    build = read_static("js", "components", "boxes", "box-build.js")
    assert 's.q("#label-current").after(s.editor.options);' in build
    warned = ".label-stage-top:has(> .geo-strip:not([hidden]))"
    assert f"{warned} > .poly-options {{ flex: 0 1 auto; order: 0;" in css
    assert ".label-stage-top:has(> .poly-options) > .geo-strip { flex-basis: 100%; }" in css


def test_the_review_bar_wraps_and_the_toast_stays_above_the_toolbar():
    label = read_label_css()
    assert ".box-threshold { display: flex; flex-wrap: wrap;" in label
    assert (
        "@container (max-width: 800px)" in label
        and ".label-current > .suggest-chip { max-inline-size: 20rem;" in label
    )
    toast = read_static("js", "shell", "toast.js")
    assert "new MutationObserver(place)" in toast  # the toolbar can move when the bar below it grows a row


def test_the_status_filters_of_the_labeled_tab_wrap_on_a_phone_instead_of_hiding_the_last_chip():
    css = read_label_css()
    phone = css[css.index("@media (pointer: coarse) {") :]
    rule = next(line for line in phone.splitlines() if line.strip().startswith(".review-statuses {"))
    assert "nowrap" not in rule and "overflow-x" not in rule  # a scroller cut "No object" with no cue


def test_a_phone_keeps_the_review_levels_in_one_row_and_the_boxes_bar_in_two_rows():
    css = read_label_css()
    # one row of four chips, not a 2 x 2 grid
    assert ".review-levels { display: flex; flex-wrap: nowrap;" in css
    # the zoom buttons are shown, only the reading is not
    assert '#label-zoom, .label-app:not([data-kind="classes"]) #label-clear { display: none; }' in css
    assert ".label-toolbar > .toolbar-break { order: 2; flex: 0 0 100%;" in css
    # the errors toggle shares row two with undo, redo, more and Mark complete: it never stands alone on a row
    assert ".label-toolbar > #label-errors { order: 4; }" in css
    assert ".label-toolbar > .label-complete { order: 5;" in css
    assert "toolbar-gap toolbar-break" in read_static("..", "templates", "index.html")
    # nothing floats over the photo but the current label: the name line is above it, the rail is a column
    assert ".label-stage-head { grid-row: 2;" in css
    assert ".label-rail { position: absolute" not in css


def test_the_label_workspace_keeps_44_px_touch_targets_between_768_and_1099_px():
    css = read_label_css()
    block = css[css.index("@media (pointer: coarse) and (min-width: 768px) and (max-width: 1099px)") :]
    selectors = (
        ".label-app .btn,",
        ".label-app .tab,",
        ".label-app .chip,",
        'input[type="range"],',
        ".label-app .segmented > button",
    )
    for selector in selectors:
        assert selector in block
    assert "min-block-size: var(--hit-min)" in block
    assert "inline-size: var(--hit-min)" in block
    shell = read_static("css", "shell.css")
    assert ".topbar .btn, .topbar-type .chip { min-block-size: var(--hit-min)" in shell


def test_the_anomaly_legend_floats_over_the_image_and_sits_below_it_on_a_phone():
    css = read_label_css()
    wide = css[css.index("/* the legend of the map floats over the bottom corner") :].split("\n}\n")[0]
    # out of the flow from 768 px: turning the map on never makes the picture smaller
    assert (
        ".label-work > .anomaly-legend { position: absolute; z-index: 4; inset-block-end: var(--space-2);"
        in wide
    )
    phone = css[css.index("@media (max-width: 767px) {  /* a phone: the legend sits below the image") :]
    assert ".label-work > .anomaly-legend { flex: 1 0 100%; }" in phone
    assert ".anomaly-legend .legend-scale { font-family: inherit; }" in css  # not the monospace font


def test_the_label_header_wraps_below_1100_px_with_a_valid_rule():
    css = read_label_css()
    assert ".label-head:has(.label-scope-host:not([hidden])) @media" not in css
    rule = (
        "@media (max-width: 1099px) { .label-head:has(.label-scope-host:not([hidden])) { flex-wrap: wrap; }"
    )
    assert rule in css


def test_the_label_header_wraps_before_the_progress_meets_the_learn_button_and_the_info_chip_wraps():
    # from 1400 px the strip did not wrap, so the progress sentence broke over the job picker
    css = read_label_css()
    assert ".label-head { flex-wrap: wrap;" in css and ".label-head { flex-wrap: nowrap;" not in css
    assert "@media (max-width: 1399px) { .label-head" not in css
    assert ".label-progress { flex: 1 1 auto; min-inline-size: min-content; }" in css
    assert ".label-progress .progress-text { flex: none;" in css and "white-space: nowrap; }" in css
    assert ".info-list .suggest-chip { flex-wrap: wrap;" in css
    assert ".info-list .suggest-name { overflow: visible;" in css


def test_the_phone_row_of_a_suggestion_keeps_its_chip_above_the_answers():
    css = read_label_css()
    # on a phone the chip says what Accept accepts, so only the state sentence and the hint give way
    assert (
        ".label-current:has(.answer-buttons) > .current-state, "
        ".label-current:has(.answer-buttons) > .current-how { display: none; }" in css
    )
    assert ".label-current:has(.answer-buttons) > .suggest-chip { max-inline-size: 100%; }" in css
    assert ".label-current:has(.answer-buttons) > .suggest-chip, " not in css


def test_the_answers_end_the_strip_so_accept_does_not_move_with_the_class_name():
    css = read_label_css()
    wide = css[css.index("/* the answers end the strip") :].split("\n}\n")[0]
    assert ".label-current > .answer-buttons { order: 1; margin-inline-start: auto; }" in wide
    assert ".label-current > .suggest-chip { flex: 0 1 auto; }" in wide
    assert "@media (min-width: 768px) {" in wide  # a phone keeps its row of three answers under the image


def test_the_class_chip_of_the_review_strip_keeps_its_name_on_a_narrow_strip():
    # the answers squeezed the chip to one letter: they take their short words
    css = read_label_css()
    assert ".label-current > .suggest-chip { max-inline-size: 20rem;" in css
    # the score and the word of the level are never cut: the anomaly threshold and the icon give way
    chip = ".label-current > .suggest-chip"
    narrow = "@container (max-width: 600px) {\n  .label-current { padding-inline: var(--space-2); }\n"
    assert f"{narrow}  {chip} .suggest-threshold {{ display: none; }}" in css
    assert "@container (max-width: 480px) {\n  .label-current > .answer-buttons .btn { padding-inline:" in css
    # while a box is edited the word goes and the icon says the level
    no_icon = ".label-current:not(:has(.current-editing)) > .suggest-chip .suggest-icon"
    assert f"{no_icon} {{ display: none; }}" in css
    assert f"{chip} .suggest-word {{ display: none; }}" not in css
    assert ".suggest-score { flex: none;" in css
    assert '.suggest-word:has(+ .suggest-score)::after { content: "·";' in css
    # the file name gives way before the chip of a suggestion
    head = ".label-stage-top:has(> .label-current > .suggest-chip) > .label-stage-head"
    assert f"{head} {{ max-inline-size: 40%; }}" in css
    assert "@container (max-width: 640px) {\n  .answer-buttons .answer-long { display: none; }" in css
    assert ".answer-buttons .answer-short { display: inline; }" in css


def test_the_segmentation_hud_stays_on_one_line_and_clear_of_the_card_and_the_tool_grid():
    """HUD: one line from 768 px, is at the top on a phone, the grid hides the hint."""
    label = read_label_css()
    assert (
        "@media (min-width: 768px) {" in label and ".poly-hud > .btn, .poly-hud-count { flex: none;" in label
    )
    assert ".poly-hud-text { flex: 1 1 0; line-height: 1.3; }" in label
    assert ".poly-hud { inset-block: var(--space-2) auto;" in label
    draw = read_static("css", "draw.css")
    assert "body.is-drawing:has(.draw-tool-panel:not([hidden])) .toasts { visibility: hidden; }" in draw


def test_the_stage_of_boxes_and_shapes_is_not_sticky_on_a_phone_so_the_tabs_stay_in_reach():
    """The tall stage of detection or segmentation covered the Classes, Boxes, Shapes and Info tabs."""
    label = read_label_css()
    assert '.label-app:not([data-kind="classes"]) .label-stage { position: static; }' in label
    assert ".label-stage:has(> .poly-options) { position: static; }" not in label
    assert ".label-stage { position: sticky; inset-block-start: 0;" in label  # classes of the whole image


def test_the_option_strip_of_shapes_keeps_one_height_so_a_change_of_tool_does_not_move_the_image():
    """The brush and the eraser wrap onto a second row; the strip holds two rows from 768 px on a tall
    window; a short one gives that room to the picture."""
    label = read_label_css()
    assert ".poly-options { align-content: flex-start; min-block-size: 5rem; }" in label
    assert "@media (min-width: 768px) and (min-height: 1000px) {\n  .poly-options { align-content" in label
    # a short window with a narrow stage: an image with masks keeps two rows, so selecting a second shape
    # (Merge joins) does not move the image
    short = label[label.index("@media (min-width: 768px) and (max-height: 999px) {") :].split("\n}\n")[0]
    assert "@container stage-top (max-width: 679px) {" in short
    assert ".poly-options:has(.poly-clean:not([hidden])) { align-content: flex-start;" in short


def test_the_hint_of_shapes_is_a_band_under_the_image_from_768_px_and_never_over_it():
    """The HUD no longer covers the image or shares its line with the buttons."""
    label = read_label_css()
    assert ".label-canvas:has(> .poly-hint) { flex-direction: column;" in label
    assert ".poly-hint { flex: none; display: flex; min-block-size: 2.75rem; }" in label
    assert ".poly-hint > .poly-hud { position: static;" in label
    editor = read_polygon_editor()
    assert 's.hint = el("div", { class: "poly-hint" }, s.hud);' in editor and "    hud: s.hint," in editor


def test_the_state_strip_of_the_label_screen_is_a_row_above_the_image_on_a_phone():
    # the strip lay over the bottom of the photo
    css = read_label_css()
    assert ".label-current { grid-row: 3; margin: 0 0 var(--space-2); justify-self: stretch; }" in css
    assert ".label-work { grid-row: 4;" in css


def test_the_tag_filter_shares_the_line_of_the_class_filter_and_add_class_is_centred():
    css = read_label_css()
    assert ".label-queue .class-filter { flex: 1 1 0; min-inline-size: 0; }" in css
    centred = ".class-add { flex: none; margin: 0; align-items: center; justify-content: center; }"
    assert centred in read_static("css", "projects.css")


def test_the_picture_of_label_never_shrinks_under_its_floor_on_a_short_window():
    """A zoomed page or a short window collapsed the picture to a strip.

    The picture keeps max(200 px, 28% of the window) and the page scrolls when the rows around it do not
    fit; one floor for every type and Check labels, so the bottom bar stays in a 1024 x 768 window.
    """
    css = read_label_css()
    pixels, percent = picture_floor(css)
    assert pixels >= 200 and percent >= 28
    assert css.count("--picture-min: max(") == 1
    work = css_rules(css, ".label-work")
    assert any("min-block-size: var(--picture-min)" in body for body in work)
    assert any("contain: size" in body for body in work)  # a tall tool rail does not push the bottom bar down
    # no later rule of the wide layouts lowers the floor (a phone has its own image row of 46% of the screen)
    wide = css[css.index("--picture-min") : css.index("/* ---------- narrower screens")]
    assert all("min-block-size: 0" not in body for body in css_rules(wide, ".label-work"))
    # the blocks around the picture grow with it, so the page scrolls instead of squeezing it
    assert "body[data-workspace] .label-layout { flex: 1 0 auto; }" in css
    assert ".label-queue { contain: size; }" in css  # the side lists scroll inside the stage height
    assert ".label-classes { contain: size; }" in css
    page = [body for body in css_rules(css, "body[data-workspace] .page") if "overflow" in body]
    assert page and all("overflow-y: auto" in body for body in page)


def test_the_notes_float_over_the_image_so_the_frame_keeps_its_size():
    page = (STATIC_DIR.parent / "templates" / "index.html").read_text(encoding="utf-8")
    canvas = page[page.index('<div class="label-canvas" id="label-canvas">') :][:300]
    assert '<div class="label-bars" id="label-bars"><p class="label-note" id="label-note"' in canvas
    css = read_label_css()
    bars = css_rules(css, ".label-bars")[0]
    assert "position: absolute;" in bars and "pointer-events: none;" in bars
    assert ".label-bars > * { pointer-events: auto;" in css


def test_the_image_number_field_is_never_narrower_than_a_touch_target():
    css = read_static("css", "label.css")
    rule = re.search(r"\.label-goto \{([^}]*)\}", css)
    assert rule is not None and "min-inline-size: 2.75rem" in rule.group(1)


def test_check_labels_puts_labeled_as_in_the_name_row_on_classes():
    css = read_label_css()
    # every image of the walk is labeled, so the strip joins the row of the name (before Saved) on every image
    classes = '.label-app[data-kind="classes"]:has(.label-check:not([hidden]))'
    assert classes + " .label-stage-head { display: contents; }" in css
    assert classes + " .label-save { order: 1; }" in css


def test_a_long_class_name_takes_two_lines_in_a_narrow_panel_instead_of_a_few_letters():
    panel = read_static("css", "label-panel.css")
    rule = next(line for line in panel.splitlines() if line.startswith(".label-classes .picker-name"))
    assert "-webkit-line-clamp: 2" in rule and "white-space: nowrap" not in rule


def test_the_current_class_of_the_side_panel_has_no_check_mark_that_takes_the_room_of_its_name():
    panel = read_static("css", "label-panel.css")
    assert ".label-classes .picker-current { display: none; }" in panel
    assert '.label-classes .picker-option[aria-selected="true"]' in panel  # the tint and the left bar mark it


def test_the_long_sentence_of_the_threshold_bar_wraps_beside_the_slider_instead_of_covering_it():
    side = read_static("css", "label-side.css")
    rule = next(line for line in side.splitlines() if line.startswith(".box-threshold { position: relative"))
    assert "grid-template-columns: minmax(min(19rem, 100%), 1fr) fit-content(50%);" in rule


def test_the_status_of_the_sam_bar_takes_two_lines_instead_of_a_few_letters():
    shapes = read_static("css", "label-shapes.css")
    rule = next(line for line in shapes.splitlines() if line.startswith(".sam-strip {"))
    assert "-webkit-line-clamp: 2" in rule and "white-space: nowrap" not in rule


def test_the_file_name_is_the_last_part_of_the_head_to_shrink():
    # the position line gives way first, with or without answers in the strip; a floor in characters
    # wider than a short name made the head narrower than its parts (Note ran under "Labeled as")
    css = read_static("css", "label.css")
    assert ".label-meta { flex: 0 1000 auto; min-inline-size: 0;" in css
    assert ".label-name { flex: 0 1 auto; min-inline-size: 0;" in css
    assert "min(16ch, 100%)" not in css
    assert "> .label-stage-head { max-inline-size: 28%; }" not in css
    # the head may take over half of the row, so a whole name fits beside the saved sign and the Note button,
    # but a long name leaves the strip room for its hints and the class of the next box
    assert "> .label-stage-head { flex: 0 1 auto; max-inline-size: min(55%, calc(100% - 26rem)); }" in css
    assert ".label-meta { flex: 0 1 auto;" in read_static("css", "label-responsive.css")


def test_the_note_button_sits_on_the_line_of_the_file_name():
    # aligned on the baseline, the centred Note button sat about 7 px under the file name
    css = read_static("css", "label.css")
    assert ".label-stage-head { display: flex; align-items: center;" in css


def test_the_stage_keeps_a_free_row_under_the_bar_for_the_toasts():
    rule = ".label-stage[data-toast-room] { padding-block-end: calc(var(--space-2) + 3.5rem); }"
    assert rule in read_label_css()


def test_the_whole_reason_no_suggestion_is_likely_floats_above_the_bar_behind_its_question_mark():
    css = read_label_css()
    assert ".threshold-info { position: relative; display: inline-flex; flex: none; }" in css
    assert ".threshold-info-panel { inset-block: auto calc(100% + var(--space-1));" in css
    assert ".threshold-complete" not in css  # no row of help text under the bar
    # the short line of the reason only ever gives way, on a narrow bar
    assert css.count("is-reason") == 1 and ".threshold-why.is-reason { position: absolute;" in css


def test_the_sentence_of_an_image_with_no_label_takes_two_lines_on_a_narrow_strip():
    # the anomaly sentence was cut in the middle of a word at 1024 px
    css = read_label_css()
    narrow = css[css.index("/* the sentence of an image with no label") :].split("\n}\n")[0]
    assert "@media (min-width: 768px) {\n  @container (max-width: 640px) {" in narrow
    assert ".label-current > .current-state:only-child {" in narrow
    assert "-webkit-line-clamp: 2;" in narrow and "font-size: var(--text-sm);" in narrow
    paint = read_static("js", "components", "label", "label-paint.js")
    assert 'class: "current-state", text: t(noLabelKey(s)), title: t(noLabelKey(s))' in paint
