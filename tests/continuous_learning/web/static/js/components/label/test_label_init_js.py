import json

from tests.continuous_learning.web.page_helpers import read_static

from continuous_learning.web.pages import STATIC_DIR


def test_the_hints_of_classification_and_anomaly_speak_of_classes_not_boxes():
    """Issue #1217: the progress line and the class counts of a type without boxes say nothing of boxes."""
    init = read_static("js", "components", "label", "label-init.js")
    assert 'hint: "ui.label.progress.hint_image"' in init
    build = read_static("js", "components", "boxes", "box-build.js")
    assert 'hint: "ui.label.progress.hint"' in build and 'hint: "ui.picker.count_hint"' in build
    assert 'hint = "ui.picker.count_hint_image"' in read_static("js", "components", "class-picker.js")
    for language in ("en", "pt"):
        texts = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8"))
        for key in ("ui.label.progress.hint_image", "ui.picker.count_hint_image"):
            lowered = texts[key].lower()
            assert not any(word in lowered for word in ("box", "caixa", "complet")), key
