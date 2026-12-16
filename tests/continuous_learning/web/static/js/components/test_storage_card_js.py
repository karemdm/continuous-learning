import json

from tests.continuous_learning.web.page_helpers import needs_node, node_json, read_static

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


@needs_node
def test_a_weights_line_gives_its_revision_and_the_versions_that_need_it():
    versions = "[1, 2, 3, 4].map((number) => ({project_name: 'Parts', type: 'detection', number}))"
    expression = (
        f"[weightsDetail({{revision: 'abcdef0123456789', versions: {versions}.slice(0, 1)}}),"
        f" weightsDetail({{revision: null, versions: {versions}}}),"
        " weightsDetail({revision: null, versions: []})]"
    )
    one, many, none = node_json(("components", "storage-card.js"), "weightsDetail", expression)
    assert one == "ui.storage.weights.revision · ui.storage.weights.needed_by"
    assert many == "ui.storage.weights.needed_by" and none == ""


def test_the_weights_texts_exist_in_both_languages():
    code = read_static("js", "components", "storage-card.js")
    assert "line(file.network, weightsDetail(file), null," in code
    for lang in ("en", "pt"):
        texts = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{lang}.json").read_text(encoding="utf-8"))
        for part in ("revision", "needed_by", "more"):
            assert texts[f"ui.storage.weights.{part}"]
