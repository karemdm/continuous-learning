import json

from tests.continuous_learning.web.page_helpers import read_data_page, read_static

from continuous_learning.core.errors import texts
from continuous_learning.web.pages import STATIC_DIR


def test_evaluate_without_reference_images_is_one_empty_state_that_opens_the_import_in_data():
    evaluate = read_static("js", "pages", "evaluate.js")
    assert (
        "if (!data.reference?.total) {" in evaluate and "drawNoReference(project, data.labeled)" in evaluate
    )
    assert '{ import: "labeled" }' in evaluate
    # a project with labeled images also offers to keep some of them (the dialog of the Data line)
    assert 'labeled > 0 ? el("a", { class: "btn btn-primary reserve-link"' in evaluate
    library = read_data_page()
    assert (
        '["labeled", "folder"].find((kind) => takeFlag("import", kind))' in library
        and "readQuery(window.location.hash)[key] === value" in library
    )
    assert "startImport(s, s.importAsked)" in library


def test_evaluate_without_a_version_says_so_and_links_to_models():
    evaluate = read_static("js", "pages", "evaluate.js")
    assert "if (cards.length === 0) {" in evaluate and "drawNoVersions(project)" in evaluate
    assert evaluate.index("if (cards.length === 0) {") < evaluate.index("if (!data.reference?.total) {")
    assert 'projectHref(project.id, "models")' in evaluate
    for lang in ("pt", "en"):
        texts = json.loads((STATIC_DIR.parent.parent / "i18n" / f"{lang}.json").read_text(encoding="utf-8"))
        assert all(texts[f"ui.evaluate.none.{key}"] for key in ("title", "text", "go"))


def test_the_likely_card_is_on_evaluate_and_its_choice_in_train_and_label_review():
    page = read_static("js", "pages", "evaluate.js")
    assert "objects ? null : createLikely(project, data.base)" in page and "showLikely(likely, card)" in page
    card = read_static("js", "components", "evaluate-likely.js")
    assert "/likely-level" in card and 'method: "PUT"' in card and 'method: "DELETE"' in card
    assert "/current" not in card  # the card never makes a version current
    assert "disabled: !reachable" in card and "drawShort" in card
    chart = read_static("js", "components", "likely-chart.js")
    assert 'class: "table-frame chart-table", hidden: true' in chart and 'role: "img"' in chart
    train = read_static("js", "components", "train-panel.js")
    assert "latestChoice(s.ctx.info().models)" in train and "s.likely.element" in train
    init = read_static("js", "components", "label", "label-init.js")
    assert "createLikelyNote(s.project.id, s.project.type, true)" in init
    assert "showChosenLevel(s);" in read_static("js", "components", "label", "label-review.js")
    css = read_static("css", "models.css")
    assert ".likely-actions .btn { min-block-size: 44px; }" in css
    for language in ("en", "pt"):
        words = texts(language)
        assert "{target}" in words["ui.likely.unreachable"] and "{model}" in words["ui.likely.use_help"]
        assert "{right}" in words["ui.likely.chosen_short"]
    assert texts("en")["ui.likely.use"] == "Use this level for the next round"
    assert "not reachable with the images kept to measure" in texts("en")["ui.likely.unreachable"]


def test_the_empty_state_without_reference_images_puts_its_buttons_on_one_row_primary_first():
    evaluate = read_static("js", "pages", "evaluate.js")
    empty = evaluate[evaluate.index("function drawNoReference(") : evaluate.index("function drawNoVersions(")]
    row = empty.index('{ class: "empty-actions" }')
    assert row < empty.index("btn btn-primary reserve-link") < empty.index('{ import: "labeled" }')
    assert empty.index('{ import: "labeled" }') < empty.index(
        'class: "btn btn-link"'
    )  # the link is under the row


def test_the_next_step_takes_the_version_the_suggestions_come_from_as_in_use():
    evaluate = read_static("js", "pages", "evaluate.js")
    assert "const suggesting = info.suggesting ?? null;" in evaluate
    assert "current: suggesting, measured, missed" in evaluate
    assert "drawNext(project, card, data.suggesting, cards)" in evaluate
    assert "cards.find((card) => card.number === data.suggesting)" in evaluate
