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
