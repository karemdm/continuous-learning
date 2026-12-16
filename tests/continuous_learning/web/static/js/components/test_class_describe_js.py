import json

from tests.continuous_learning.web.page_helpers import read_static

from continuous_learning.projects.project_models import CLASS_DESCRIPTION_MAX
from continuous_learning.web.pages import STATIC_DIR


def test_the_field_stops_at_the_limit_of_the_api():
    script = read_static("js", "components", "class-describe.js")
    assert f"DESCRIPTION_MAX = {CLASS_DESCRIPTION_MAX};" in script
    assert "field.input.maxLength = DESCRIPTION_MAX" in script


def test_the_description_is_sent_to_the_class_and_a_refusal_keeps_the_dialog_open():
    script = read_static("js", "components", "class-describe.js")
    assert 'method: "PATCH"' in script and "body: { description: field.input.value }" in script
    assert "return false;" in script


def test_settings_classes_open_the_dialog_from_a_button_of_each_row():
    row = read_static("js", "components", "class-row.js")
    panel = read_static("js", "components", "class-panel.js")
    assert row.count("describeButton(item, handlers)") == 3  # defined once, used in both rows
    assert "describeClass(s.base, item" in panel


def test_the_words_of_the_dialog_exist_in_both_languages():
    for language in ("en", "pt"):
        words = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8"))
        for key in ("title", "intro", "label", "save"):
            assert words[f"ui.class.description_{key}"]
        assert words["ui.class.describe"]
