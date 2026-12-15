import json

from tests.continuous_learning.web.page_helpers import read_static

from continuous_learning.web.pages import STATIC_DIR


def test_the_training_set_dialog_warns_of_the_classes_a_part_holds_none_of():
    dialog = read_static("js", "components", "training-set-dialog.js")
    assert "preview.empty" in dialog and "ui.trainset.few.empty" in dialog
    assert "preview.few.length === 0 && preview.empty.length === 0" in dialog
    for language in ("pt", "en"):
        path = STATIC_DIR.parents[1] / "i18n" / f"{language}.json"
        words = json.loads(path.read_text(encoding="utf-8"))
        assert "{classes}" in words["ui.trainset.few.empty"]
