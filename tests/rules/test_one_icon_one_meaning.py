"""One icon, one meaning.

"Open Data" shows the picture of the Data section, the Label tag has its hole as in the sidebar, Activity is
not the reload arrow, and App settings (a gear) differs from the Settings of a project (sliders).
"""

import re
from pathlib import Path

WEB = Path(__file__).resolve().parents[2] / "src" / "continuous_learning" / "web"
RELOAD = "M21 12a9 9 0 1 1-3-6.7"


def macro(name: str) -> str:
    text = (WEB / "templates" / "_icons.html").read_text(encoding="utf-8")
    start = text.index(f'name == "{name}"')
    return text[start : text.index("{%- e", start)]


def test_the_next_step_imports_with_the_upload_icon_and_labels_with_the_tag():
    summary = (WEB / "static" / "js" / "components" / "project-summary.js").read_text(encoding="utf-8")
    line = next(text for text in summary.splitlines() if text.startswith("  images: {"))
    assert 'icon: "upload"' in line
    line = next(text for text in summary.splitlines() if text.startswith("  label: {"))
    assert 'icon: "tag"' in line


def test_the_tag_of_the_scripts_has_the_hole_of_the_sidebar_tag():
    icons = (WEB / "static" / "js" / "shell" / "icons.js").read_text(encoding="utf-8")
    tag = re.search(r'^\s*tag: "([^"]+)"', icons, re.MULTILINE)
    assert tag and "a1.2 1.2" in tag.group(1)


def test_activity_is_not_the_reload_arrow():
    assert RELOAD not in macro("activity")


def test_app_settings_and_project_settings_have_different_icons():
    base = (WEB / "templates" / "base.html").read_text(encoding="utf-8")
    # the sections of a project draw icon(section); every link to the app settings draws the gear
    assert 'icon("settings")' not in base
    assert base.count('icon("app_settings")') == 3
    assert macro("app_settings") != macro("settings")


def test_the_copy_icon_only_copies():
    """Compare drew the two squares of Copy; Copy path had no icon and read as a heading."""
    scripts = WEB / "static" / "js" / "components"
    card = (scripts / "version-card.js").read_text(encoding="utf-8")
    assert 'icon("compare"), el("span", { text: t("ui.models.compare.with") })' in card
    for name in ("path-line.js",):  # the Settings storage card uses this Copy path too
        assert 'icon("copy")' in (scripts / name).read_text(encoding="utf-8"), name
