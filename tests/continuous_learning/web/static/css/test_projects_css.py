import re

from tests.continuous_learning.web.page_helpers import read_label_css, read_static

from continuous_learning.web.pages import STATIC_DIR


def test_class_chips_of_a_run_wrap_as_whole_chips_and_the_label_filter_rules_stay_scoped():
    projects = read_static("css", "projects.css")
    chip = projects[projects.index("\n.class-chip {") :]
    chip = chip[: chip.index("}")]
    assert "white-space: nowrap" in chip  # a chip never breaks inside
    assert ".class-chip-name { min-inline-size: 0; overflow: hidden; text-overflow: ellipsis;" in projects
    assert "flex-wrap: wrap; gap: var(--space-1_5) var(--space-2)" in projects
    label = read_label_css()
    # the chips of the class filter (one scrolling row on a phone) must not reach the chips of a run
    assert not re.search(r"^\s*\.class-chips \{", label, re.MULTILINE)
    assert label.count(".class-filter .class-chips {") == 2
    models = read_static("css", "models.css")
    assert ".run-history-cards > li {" in models and ".run-history-cards li {" not in models


def test_the_picker_styles_keep_a_ring_that_shows_on_any_colour_and_a_touch_size():
    css = (STATIC_DIR / "css" / "projects.css").read_text(encoding="utf-8")
    handle = re.search(r"\.picker-handle \{([^}]*)\}", css)
    assert handle is not None
    # the swatch ring of the colour system: a surface halo and the text colour (see test_contrast)
    assert "var(--surface)" in handle.group(1) and "var(--text)" in handle.group(1)
    assert "touch-action: none" in css and "var(--hit-min)" in css
    assert ".picker-area:focus-visible" in css


def test_the_number_tiles_use_the_system_face_and_a_speed_is_a_neutral_badge():
    css = read_static("css", "projects.css")
    tile = css[css.index(".metric-value {") :].splitlines()[0]
    assert "var(--mono)" not in tile and "tabular-nums" in tile
    models_css = read_static("css", "models.css")
    assert "var(--mono)" not in models_css[models_css.index(".box-tile .metric-value") :].splitlines()[0]
    picker = read_static("js", "components", "model-picker.js")
    assert 'badge-warn"' not in picker and 'speed === "good" ?' not in picker


def test_on_a_phone_the_primary_page_action_comes_first():
    css = (STATIC_DIR / "css" / "projects.css").read_text(encoding="utf-8")
    assert ".page-head-buttons > .btn-primary { order: -1; }" in css
    assert ".next-step-actions > .btn-primary { order: -1; flex: 1 1 100%;" in css


def test_an_overview_card_alone_on_its_row_takes_the_whole_row():
    projects = read_static("css", "projects.css")
    lone = ".overview-columns:not(:has(> #project-classes:not([hidden]))) > #project-labels,"
    assert lone in projects
    assert projects[projects.index(lone) :].split("}")[0].endswith("{ grid-column: 1 / -1; ")


def test_the_name_error_of_the_add_class_form_wraps_inside_its_column():
    projects = read_static("css", "projects.css")
    # the form keeps its fields on one line (nowrap): the message must not inherit that
    assert (
        ".class-add { display: flex;" in projects
        and "white-space: nowrap" in projects.split(".class-add {")[1].split("}")[0]
    )
    assert ".class-add .field-error { white-space: normal;" in projects


def test_the_progress_hint_uses_the_card_width_and_a_defect_note_spans_the_bar_column():
    css = read_static("css", "projects.css")
    hint = re.search(r"\.goal-hint \{([^}]*)\}", css)
    assert hint is not None and "max-inline-size" not in hint.group(1)
    assert ".goal-defect .goal-note { grid-column: 3 / -1; }" in css  # under the bar column
    assert ".goal-note, .goal-defect .goal-note { grid-column: 1 / -1;" in css  # its own line on a phone


def test_the_labels_list_the_progress_rows_and_the_labeled_bar_use_the_whole_card():
    css = read_static("css", "projects.css")
    for selector in (".labels-list", ".goal-row, .goal-project", ".labels-card", ".goal-card"):
        assert "max-inline-size" not in css.split(selector + " {")[1].split("}")[0], selector
    row = css.split(".goal-row, .goal-project {")[1].split("}")[0]
    assert "minmax(5rem, 1fr) minmax(9rem, 28rem)" in row  # the bar grows, the note column ends at the edge
    assert ".goal-note .btn-link { padding-inline: 0; text-align: start; }" in css  # wraps left
    assert ".metric:has(> .metric-value > .mini-bar) { justify-content: stretch; }" in css  # full width


def test_the_name_of_a_task_in_the_overview_wraps_even_with_no_space():
    css = read_static("css", "projects.css")
    # the cells of the tasks table do not wrap by default: the name has to say it, with a width of its own
    assert (
        ".tasks-table .cell-name { min-inline-size: 7rem; font-weight: var(--weight-medium);"
        " overflow-wrap: anywhere; white-space: normal; }" in css
    )


def test_the_progress_of_a_task_spans_its_column_with_the_numbers_under_it_in_both_tasks_tables():
    css = read_static("css", "projects.css")
    assert ".tasks-table .cell-progress { min-inline-size: 9rem; white-space: normal; }" in css  # it wraps
    assert ".tasks-table .cell-progress .mini-bar { display: block; inline-size: 100%; }" in css
    assert "mini-bar" not in read_static("css", "data.css")  # no second bar width on the Data page


def test_the_description_in_settings_keeps_the_line_breaks_that_were_typed():
    assert "#project-facts dd { white-space: pre-line; }" in read_static("css", "projects.css")


def test_the_progress_of_the_projects_table_wraps_below_a_wide_screen_and_the_date_below_1024px():
    css = read_static("css", "projects.css")
    assert ".projects-table td { white-space: nowrap; }" in css
    narrow = css.split("@media (max-width: 1399px) {", 1)[1].split("}", 1)[0]
    assert ".projects-table td.cell-labeled { white-space: normal;" in narrow
    assert "cell-updated" not in narrow
    assert (
        ".projects-table td.cell-updated { white-space: normal; }"
        in css.split("@media (max-width: 1023px) {", 1)[1]
    )


def test_the_annotation_types_table_stacks_into_cards_on_a_phone_with_the_column_title_of_each_value():
    css = read_static("css", "projects.css")
    assert ".types-table tbody td[data-label]::before { content: attr(data-label)" in css
    assert ".table-frame:has(> .types-table) { overflow: visible;" in css
    code = read_static("js", "components", "project-types.js")
    assert code.count('"data-label": t("ui.') == 3 and 'class: "table types-table"' in code


def test_the_title_of_a_number_column_ends_where_its_numbers_end():
    css = read_static("css", "projects.css")
    assert "th.num .th-sort { flex-direction: row-reverse; }" in css


def test_the_labels_rows_keep_name_count_and_link_together_at_the_left_of_a_wide_card():
    css = read_static("css", "projects.css")
    assert (
        ".labels-list { display: grid; grid-template-columns: minmax(0, 24rem) auto auto; "
        "justify-content: start;" in css
    )


def test_the_type_column_of_the_projects_list_is_wide_enough_for_two_chips_a_line():
    css = read_static("css", "projects.css")
    assert ".projects-table td.cell-type { min-inline-size: 17rem; }" in css


def test_the_type_column_gives_room_to_the_row_menu_below_1200px_so_the_table_does_not_scroll():
    css = read_static("css", "projects.css")
    narrow = css.split("@media (max-width: 1199px) {", 1)[1].split("\n", 1)[0]
    assert ".projects-table td.cell-type { min-inline-size: 13rem; }" in narrow


def test_the_note_under_the_classes_table_keeps_a_section_gap():
    assert ".class-table + p { margin-block-start: var(--space-3); }" in read_static("css", "projects.css")
