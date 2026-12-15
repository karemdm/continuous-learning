import json

from tests.continuous_learning.web.page_helpers import read_static

from continuous_learning.web.pages import STATIC_DIR


def test_the_archive_card_has_cancel_and_reports_what_was_restored_and_skipped():
    card = read_static("js", "components", "archive-card.js")
    assert "/api/jobs/${jobId}/cancel" in card and "ui.archive.card.cancel_import_note" in card
    assert "ui.archive.card.restored" in card and "ui.archive.card.skipped" in card
    assert "images_missing" in card and "ui.archive.card.no_images" in card  # a file without images says so
    assert 'code.startsWith("archive_") ? null : nothing' in card  # a refused file says why, once
    texts = json.loads((STATIC_DIR.parent.parent / "i18n" / "en.json").read_text(encoding="utf-8"))
    for code in (
        "archive_exists",
        "archive_folder_not_found",
        "archive_invalid",
        "archive_newer_format",
        "archive_damaged",
    ):
        assert f"error.{code}" in texts
