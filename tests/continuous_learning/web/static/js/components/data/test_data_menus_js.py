import json

from tests.continuous_learning.web.page_helpers import read_static

from continuous_learning.web.pages import STATIC_DIR


def test_the_empty_data_hint_names_the_import_button_of_the_type():
    menus = read_static("js", "components", "data", "data-menus.js")
    assert "labeledHint(s)" in menus
    for language in ("en", "pt"):
        texts = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8"))
        assert texts["ui.boximport.entry"] in texts["ui.data.empty.labeled_boxes"]
        assert texts["ui.shapeimport.entry"] in texts["ui.data.empty.labeled_shapes"]


def test_a_phone_keeps_the_data_actions_on_one_row_with_trash_and_learn_in_a_more_menu():
    menus = read_static("js", "components", "data", "data-menus.js")
    assert '"[data-more-menu]"' in menus and 'label: t("ui.data.more")' in menus
    assert "learnButton()?.click()" in menus and "item.disabled = source.disabled;" in menus
    css = read_static("css", "data.css")
    assert ".data-actions > #data-trash, .data-actions .learn-button { display: none; }" in css
    assert ".data-actions > [data-more-menu] { display: none; }" in css
    for language in ("en", "pt"):
        texts = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8"))
        assert texts["ui.data.more"]
