from tests.continuous_learning.web.page_helpers import read_static


def test_the_type_switch_stays_on_phones_as_a_row_of_the_top_bar():
    css = read_static("css", "shell.css")
    assert ".topbar-type { order: 10; flex: 1 0 100%; }" in css
    assert "min-block-size: 44px" in css[css.index(".topbar-type .type-switcher > button {") :]
