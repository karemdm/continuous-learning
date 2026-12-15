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


def test_the_import_and_export_menus_of_data_open_from_the_left_edge_of_their_button():
    """A wide menu right-aligned to its button slid under the sidebar (#884)."""
    css = (STATIC_DIR / "css" / "data.css").read_text(encoding="utf-8")
    assert ".data-actions [data-import-menu] .menu-list { inset-inline: 0 auto;" in css
    desktop = css[css.index("@media (min-width: 768px) {") :][:160]
    assert ".data-actions [data-export-menu] .menu-list { inset-inline: 0 auto; }" in desktop


def test_a_phone_gets_one_add_images_menu_instead_of_three_buttons():
    css = read_static("css", "data.css")
    assert ".add-menu { display: none; }" in css
    block = css[css.index("@media (max-width: 899px)") :]
    assert ".add-buttons { display: none; }" in block and ".add-menu { display: block;" in block


def test_the_tasks_table_of_a_phone_has_no_sideways_scroll():
    css = read_static("css", "data.css")
    assert "@media (max-width: 600px) {\n  .tasks-table, .tasks-table tbody { display: block; }" in css
