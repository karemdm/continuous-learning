import json

from tests.continuous_learning.web.page_helpers import COMPONENTS, read_static

from continuous_learning.web.pages import STATIC_DIR


def test_both_places_that_choose_a_class_colour_use_the_one_dialog():
    panel = (COMPONENTS / "class-panel.js").read_text(encoding="utf-8")
    assert panel.count("chooseColor(") == 2  # the new-class form and Settings > classes


def test_the_classes_of_boxes_have_their_own_intro():
    panel = read_static("js", "components", "class-panel.js")
    assert 'BOX_TYPES.has(type) ? "ui.project.classes.intro_boxes"' in panel
    for language in ("en", "pt"):
        words = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8"))
        assert "normal" not in words["ui.project.classes.intro_boxes"]
