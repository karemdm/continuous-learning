from tests.continuous_learning.web.page_helpers import read_static

from continuous_learning.web.pages import STATIC_DIR


def test_the_activity_button_has_a_visible_name_like_the_other_icon_buttons():
    shell = (STATIC_DIR.parent / "templates" / "base.html").read_text(encoding="utf-8")
    button = shell[shell.index('id="activity-button"') : shell.index('id="activity-count"')]
    assert 'data-i18n-title="ui.activity.label"' in button


def test_language_and_theme_are_direct_controls_in_the_top_bar_and_stay_in_the_menu_on_narrow_screens():
    # issue #1299
    page = read_static("..", "templates", "base.html")
    assert page.count("data-lang-pick=") == 1 and 'id="theme-button"' in page  # the loop draws EN and PT
    assert page.count("menu-narrow") >= 5  # the menu groups are hidden when the bar has the controls
    css = read_static("css", "shell.css")
    assert "@media (min-width: 768px) { .menu-narrow { display: none; } }" in css
    assert ".topbar-lang, .topbar-theme { display: none; }" in css
    topbar = read_static("js", "shell", "topbar.js")
    assert "THEMES[(THEMES.indexOf(theme) + 1) % THEMES.length]" in topbar and "ui.theme.tooltip" in topbar
