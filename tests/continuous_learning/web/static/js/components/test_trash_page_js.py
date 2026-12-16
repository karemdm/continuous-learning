import json

from tests.continuous_learning.web.page_helpers import read_static

from continuous_learning.web.pages import STATIC_DIR

KEYS = (
    "title",
    "heading",
    "intro",
    "none",
    "count.one",
    "count.other",
    "deleted_at",
    "restore",
    "delete",
    "empty",
    "busy",
    "confirm.final",
    "confirm.one_title",
    "confirm.all_title",
)


def test_the_page_lists_restores_deletes_and_empties_through_the_api():
    code = read_static("js", "components", "trash-page.js")
    assert 'api("/api/trash", { quiet: true })' in code
    assert "/api/trash/${encodeURIComponent(item.id)}/restore" in code
    assert 'method: "DELETE"' in code and '"/api/storage/trash/clear"' in code
    assert "formatSize" not in code and "bytes" not in code  # no size on this page
    assert "disabled: busy," in code  # delete for good waits for the queue; restore does not


def test_the_texts_exist_in_both_languages():
    for lang in ("en", "pt"):
        texts = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{lang}.json").read_text(encoding="utf-8"))
        for key in KEYS:
            assert texts[f"ui.trash.{key}"], (lang, key)
