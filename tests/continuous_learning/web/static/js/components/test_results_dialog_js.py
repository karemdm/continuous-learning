import json

from tests.continuous_learning.web.page_helpers import read_static

from continuous_learning.web.pages import STATIC_DIR


def test_the_results_dialog_posts_the_scope_the_task_and_the_type():
    dialog = read_static("js", "components", "results-dialog.js")
    assert "/export/results" in dialog and "sendToFolder" in dialog
    assert "body.ids = s.selected" in dialog and "body.task = s.task.id" in dialog
    assert "type: s.project.type" in dialog


def test_the_results_dialog_says_what_each_type_writes_in_both_languages():
    dialog = read_static("js", "components", "results-dialog.js")
    keys = [f"ui.export.results.{name}" for name in ("written", "written_anomaly", "written_objects")]
    for key in [*keys, "ui.export.results.title", "ui.export.results.kept", "ui.export.results.intro"]:
        assert f'"{key}"' in dialog
    for language in ("pt", "en"):
        words = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8"))
        assert "results_coco.json" in words["ui.export.results.written_objects"]
        assert "{name}" in words["ui.export.results.intro"]


def test_the_export_menu_and_card_offer_the_results():
    menus = read_static("js", "components", "data", "data-menus.js")
    assert "openResultsDialog" in menus and "ui.export.menu.results" in menus
    card = read_static("js", "components", "export-card.js")
    assert "ui.export.card.format.results" in card and "ui.export.card.without_answer" in card
