import json

from tests.continuous_learning.web.page_helpers import read_static

from continuous_learning.web.pages import STATIC_DIR


def test_the_run_folders_left_by_jobs_have_a_block_to_clear_in_both_languages():
    code = read_static("js", "components", "storage-card.js")
    assert 'folderBlock("runs", storage.caches.runs, busy, load, storage.paths.runs)' in code
    for lang in ("en", "pt"):
        texts = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{lang}.json").read_text(encoding="utf-8"))
        for part in ("title", "help", "confirm", "what"):
            assert texts[f"ui.storage.kind.runs.{part}"]


def test_the_trash_block_empties_the_trash_and_links_to_its_page():
    code = read_static("js", "components", "storage-card.js")
    assert "trashBlock(storage.caches.trash, busy, load, storage.paths.trash)" in code
    assert 'path: "/api/storage/trash/clear"' in code and 'href: "#/settings/trash"' in code
    assert 'note: t("ui.trash.confirm.final")' in code  # not "the app makes it again"
