from tests.continuous_learning.web.page_helpers import read_static


def test_the_type_switch_stays_on_phones_as_a_row_of_the_top_bar():
    css = read_static("css", "shell.css")
    assert ".topbar-type { order: 10; flex: 1 0 100%; }" in css
    assert "min-block-size: 44px" in css[css.index(".topbar-type .type-switcher > button {") :]


def test_the_top_bar_stays_in_view_on_a_wide_screen_and_table_heads_stop_under_it():
    css = read_static("css", "shell.css")
    wide = css[css.index("@media (min-width: 768px) {\n  /* the bar stays") :]
    wide = wide[: wide.index("\n}\n")]
    assert "body:not([data-workspace]) .topbar { position: sticky; inset-block-start: 0;" in wide
    assert "body:not([data-workspace]) .table thead th { inset-block-start: 48px; }" in wide
    assert "body:not([data-workspace]) .table-frame .table thead th { inset-block-start: 0; }" in wide


def test_the_status_of_an_activity_row_without_a_button_ends_at_the_right_edge_of_the_row():
    css = read_static("css", "shell.css")
    assert ".activity-page-list .activity-state:last-child { grid-column: 3 / -1; justify-self: end; }" in css
