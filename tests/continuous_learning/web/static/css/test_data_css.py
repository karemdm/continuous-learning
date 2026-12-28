import re

from tests.continuous_learning.web.page_helpers import read_static

from continuous_learning.web.pages import STATIC_DIR


def test_the_data_stylesheet_uses_only_tokens_and_no_raw_colours():
    css = re.sub(r"/\*.*?\*/", "", (STATIC_DIR / "css" / "data.css").read_text(encoding="utf-8"), flags=re.S)
    assert not re.search(r"#[0-9a-fA-F]{3,8}\b|rgb\(|hsl\(", css), "colours belong in tokens.css"
    defined: set[str] = set()
    for sheet in ("tokens.css", "app.css", "projects.css", "data.css"):
        sheet_text = (STATIC_DIR / "css" / sheet).read_text(encoding="utf-8")
        defined.update(re.findall(r"(--[\w-]+)\s*:", sheet_text))
    used = set(re.findall(r"var\((--[\w-]+)", css))
    assert not used - defined, f"undefined custom properties: {sorted(used - defined)}"


def test_import_and_export_open_from_the_right_edge_of_their_button_and_import_from_the_left_on_a_phone():
    """Both sit at the right end of the header: from the left edge a menu ran past the window."""
    css = (STATIC_DIR / "css" / "data.css").read_text(encoding="utf-8")
    assert ":is([data-import-menu], [data-export-menu]) .menu-list { inset-inline: auto 0;" in css
    phone = css[css.index("@media (max-width: 767px)") :]
    assert "[data-import-menu] .menu-list { inset-inline: 0 auto; }" in phone


def test_a_phone_gets_one_add_images_menu_instead_of_three_buttons():
    css = read_static("css", "data.css")
    assert ".add-menu { display: none; }" in css
    block = css[css.index("@media (max-width: 899px)") :]
    assert ".add-buttons { display: none; }" in block and ".add-menu { display: block;" in block


def test_the_tasks_table_of_a_phone_has_no_sideways_scroll():
    css = read_static("css", "data.css")
    assert "@media (max-width: 600px) {\n  .tasks-table, .tasks-table tbody { display: block; }" in css


def test_the_progress_of_a_task_wraps_so_the_table_fits_a_narrow_frame():
    css = read_static("css", "data.css")
    assert ".tasks-table .cell-progress { white-space: normal; }" in css


def test_the_name_of_a_task_keeps_its_width_and_wraps_even_a_name_with_no_space():
    css = read_static("css", "data.css")
    assert ".tasks-table .task-cell { display: table-cell; min-inline-size: min(12rem, 100%);" in css
    # the minimum width above keeps `anywhere` from shrinking the column to a letter
    assert ".task-name { overflow-wrap: anywhere; white-space: normal; }" in css


def test_the_data_header_buttons_keep_their_label_on_one_line_and_the_title_gives_way():
    css = read_static("css", "data.css")
    desktop = css[css.index("  .data-head { flex-wrap: nowrap; }") :]
    desktop = desktop[: desktop.index("\n}")]
    assert ".data-title { flex: 1 1 0; }" in desktop
    assert ".data-actions > *, .data-actions .learn-host > .btn { flex-shrink: 0; }" in desktop
    assert ".data-actions .btn { white-space: nowrap; overflow-wrap: normal; }" in desktop


def test_the_reason_learn_is_off_is_written_whole_under_the_buttons_and_not_cut():
    css = read_static("css", "data.css")
    desktop = css[css.index("  .data-head { flex-wrap: nowrap; }") :]
    desktop = desktop[: desktop.index("\n}")]
    assert ".data-actions { flex: 0 1 auto; flex-wrap: wrap;" in desktop
    rule = next(line for line in desktop.splitlines() if ".data-actions .learn-reason" in line)
    assert "flex: 1 1 100%" in rule and "min-inline-size: 100%" in rule
    assert "ellipsis" not in rule and "nowrap" not in rule


def test_a_phone_shows_one_result_strip_of_data_at_a_time():
    css = (STATIC_DIR / "css" / "data.css").read_text(encoding="utf-8")
    assert "#data-report:has(~ #data-export > .export-card:not([hidden])) { display: none; }" in css
    assert css.index("@media (max-width: 767px) { #data-report:has(") > css.index(".report-actions")


def test_a_phone_shows_trash_and_learn_as_icon_buttons_named_by_their_words():
    css = read_static("css", "data.css")
    phone = css.split("@media (max-width: 767px)")[1]
    assert ".data-actions > #data-trash, .data-actions .learn-button { inline-size: var(--hit-min);" in phone
    assert ".data-trash-label, .data-actions .learn-label { position: absolute;" in phone
    assert "data-more-menu" not in css
    page = (STATIC_DIR.parent / "templates" / "index.html").read_text(encoding="utf-8")
    assert (
        'id="data-trash" hidden data-i18n-title="ui.data.trash.open"' in page and "data-more-menu" not in page
    )


def test_the_search_keeps_room_for_its_placeholder_and_the_open_panel_hides_the_same_chips_in_the_toolbar():
    css = read_static("css", "data.css")
    assert "min-inline-size: min(22rem, 100%); }" in css[css.index("#data-search {") :].split("\n")[0]
    assert "field-sizing: content; }" in css[css.index(".data-search-mode { flex: none;") :].split("\n")[0]
    assert ".active-filters[hidden], .library-bar[data-open] .active-filters { display: none; }" in css


def test_on_a_phone_select_all_starts_at_the_left_edge():
    css = read_static("css", "data.css")
    assert "#select-all { margin-inline-start: 0; }" in css
