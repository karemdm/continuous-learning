from tests.continuous_learning.web.page_helpers import read_static

from continuous_learning.core.errors import texts
from continuous_learning.web.pages import STATIC_DIR


def test_the_overview_labels_card_is_a_four_column_grid_without_its_own_legend():
    summary = read_static("js", "components", "labels-card.js")
    assert "provenance-legend" not in summary and "createProvenanceLegend" not in summary
    assert 'class: "labels-marker"' in summary and "none: null" in summary  # To label: an empty marker cell
    css = read_static("css", "projects.css")
    assert ".labels-row { display: grid; grid-template-columns: 24px minmax(0, 1fr) 5rem auto;" in css
    assert ".labels-link { grid-column: 2 / -1;" in css  # under the name on a phone


def test_the_overview_labels_title_sits_above_its_card_like_classes():
    summary = read_static("js", "components", "labels-card.js")
    head = 'el("div", { class: "section-head" }, el("h2", { class: "section-title"'
    assert head + ', text: t("ui.project.labels.title")' in summary
    assert '{ class: "labels-card" }' in summary
    assert 'class="section labels-card"' not in (STATIC_DIR.parent / "templates" / "index.html").read_text(
        encoding="utf-8"
    )


def test_a_type_of_boxes_counts_the_images_with_likely_boxes_waiting_and_links_to_them():
    card = read_static("js", "components", "labels-card.js")
    assert "/suggestions/summary`" in card and "found.images?.likely ?? 0" in card
    assert 'labelsRow("suggestion", t("ui.project.labels.likely_boxes"), images' in card
    assert "onClick: () => toReview(projectId)" in card
    assert "...boxes, ...marks)" in card
    summary = read_static("js", "components", "project-summary.js")
    assert "readLikelyBoxes(project)," in summary
    assert "markRows(marks, project, labelsRow), likelyBoxes)" in summary
    for language in ("en", "pt"):
        assert texts(language)["ui.project.labels.likely_boxes"]
