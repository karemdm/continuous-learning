import json

from tests.continuous_learning.web.page_helpers import read_label_css, read_static

from continuous_learning.web.pages import STATIC_DIR


def test_a_button_with_visible_words_is_named_with_them(client):
    """WCAG 2.5.3: the project switcher and the task button are named from what they show."""
    sidebar = read_static("js", "shell", "sidebar.js")
    assert 't("ui.nav.switch_project_named", { name: state.name })' in sidebar
    assert "data-i18n-aria-label" not in client.get("/").text.split('id="project-switcher"')[1].split(">")[0]
    summary = read_static("js", "components", "project-summary.js")
    assert '"aria-label": t("ui.tasks.show_named", { name: task.name })' in summary
    en = json.loads((STATIC_DIR.parents[1] / "i18n" / "en.json").read_text(encoding="utf-8"))
    assert en["ui.tasks.show_named"].replace(" of {name}", "") == en["ui.tasks.show"]
    assert en["ui.nav.switch_project_named"].startswith("{name}")


def test_a_phone_has_the_bottom_bar_and_no_drawer_that_repeats_it():
    """The menu button opened the sidebar as a drawer with the same places as the bottom bar."""
    sidebar = read_static("js", "shell", "sidebar.js")
    assert "sidebar.inert = matches(PHONE);" in sidebar and "drawer" not in sidebar
    assert "open-drawer" not in (STATIC_DIR.parent / "templates" / "base.html").read_text(encoding="utf-8")
    css = read_static("css", "shell.css")
    assert ".sidebar { display: none; }" in css


def test_every_section_keeps_the_sidebar_the_person_chose_and_label_has_a_page_title_like_the_others():
    sidebar = read_static("js", "shell", "sidebar.js")
    assert "return !matches(WIDE);" in sidebar and 'section === "label"' not in sidebar
    css = read_label_css()
    head = css[css.index(".label-head .area-title") :].splitlines()[0]
    assert "var(--text-xl)" in head and "label-project" not in css
    page = (STATIC_DIR.parent / "templates" / "index.html").read_text(encoding="utf-8")
    assert "label-project" not in page


def test_a_resize_that_changes_the_layout_closes_the_peek():
    sidebar = read_static("js", "shell", "sidebar.js")
    assert 'window.addEventListener("resize"' in sidebar and "layoutKey()" in sidebar
