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
