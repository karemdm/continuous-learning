from tests.continuous_learning.web.page_helpers import read_static

from continuous_learning.web.pages import STATIC_DIR


def test_the_activity_button_has_a_visible_name_like_the_other_icon_buttons():
    shell = (STATIC_DIR.parent / "templates" / "base.html").read_text(encoding="utf-8")
    button = shell[shell.index('id="activity-button"') : shell.index('id="activity-count"')]
    assert 'data-i18n-title="ui.activity.label"' in button


def test_language_and_theme_are_direct_controls_in_the_top_bar_and_stay_in_the_menu_on_narrow_screens():
    page = read_static("..", "templates", "base.html")
    assert page.count("data-lang-pick=") == 1 and 'id="theme-button"' in page  # the loop draws EN and PT
    css = read_static("css", "shell.css")
    # the menu holds only theme and language, so it is gone when the bar has them
    assert "@media (min-width: 768px) { .topbar-more { display: none; } }" in css
    menu = page[page.index('id="app-menu-panel"') : page.index("</header>")]
    assert "data-theme-choice" in menu and "data-lang-choice" in menu
    # App settings is in the sidebar and the bottom bar, the shortcuts in Help and on the ? key
    assert 'href="#/settings"' not in menu and "menu-shortcuts" not in menu
    assert ".topbar-lang, .topbar-theme { display: none; }" in css
    topbar = read_static("js", "shell", "topbar.js")
    assert "THEMES[(THEMES.indexOf(theme) + 1) % THEMES.length]" in topbar and "ui.theme.tooltip" in topbar


def test_the_languages_come_in_the_same_order_in_the_top_bar_the_menu_and_settings():
    shell = read_static("..", "templates", "base.html")
    settings = read_static("..", "templates", "index.html")
    assert shell.count('for choice in ("pt", "en")') == 2 and 'for choice in ("en", "pt")' not in shell
    assert 'for choice in ("pt", "en")' in settings
