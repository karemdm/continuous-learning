# ruff: noqa: E501 (lines of JavaScript)
import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node, read_static

from continuous_learning.core.errors import texts
from continuous_learning.web.pages import STATIC_DIR

MODULE = ("components", "labels-card.js")
URLS = {
    name: json.dumps(STATIC_DIR.joinpath("js", *path).as_uri())
    for name, path in {
        "filter": ("shell", "image-filter.js"),
        "project": ("shell", "current-project.js"),
    }.items()
}

CARD = f"""
globalThis.location = {{ hash: "" }};
const filter = await import({URLS["filter"]});
(await import({URLS["project"]})).setCurrentProject({{ id: "p1", name: "P" }});
"""
CARD += """
const host = document.createElement("section");
const review = { labeled: 5, batch_accepted: 0, to_review: 3, likely: 2, uncertain: 1, dont_know: 0, to_label: 7, held_back: 0 };
const rows = () => host.querySelectorAll(".labels-row").map((row) => [row.querySelector(".labels-label").textContent, row.querySelector(".labels-count").textContent, row.querySelector(".labels-link").children.length]);
"""


@needs_node
def test_the_overview_labels_card_is_a_four_column_grid_without_its_own_legend():
    shown = dom_run(
        MODULE,
        CARD
        + """
        mod.drawLabels(host, review, "p1");
        const markers = host.querySelectorAll(".labels-row").map((row) => row.querySelector(".labels-marker").children.length);
        const cells = host.querySelector(".labels-row").children.map((cell) => cell.className);
        return { markers, cells, legend: host.querySelector(".provenance-legend") };
        """,
    )
    # a sample for a person and for a suggestion; To label: an empty marker cell
    assert shown["markers"] == [1, 1, 0] and shown["legend"] is None
    assert shown["cells"] == ["labels-name", "labels-count num", "labels-link"]
    css = read_static("css", "projects.css")
    assert ".labels-row { display: grid; grid-template-columns: 24px minmax(0, 1fr) 5rem auto;" in css
    assert ".labels-link { grid-column: 2 / -1;" in css  # under the name on a phone


@needs_node
def test_the_overview_labels_title_sits_above_its_card_like_classes():
    shown = dom_run(
        MODULE,
        CARD
        + """
        mod.drawLabels(host, review, "p1");
        return host.children.map((child) => [child.className, child.querySelector("h2")?.className ?? null, child.textContent.startsWith("ui.project.labels.title")]);
        """,
    )
    assert shown == [["section-head", "section-title", True], ["labels-card", None, False]]
    page = (STATIC_DIR.parent / "templates" / "index.html").read_text(encoding="utf-8")
    assert 'class="section labels-card"' not in page


@needs_node
def test_a_type_of_boxes_counts_the_images_with_likely_boxes_waiting_and_links_to_them():
    shown = dom_run(
        MODULE,
        CARD
        + """
        const asked = [];
        globalThis.fetch = async (url) => {
          asked.push(String(url));
          return { ok: true, status: 200, json: async () => ({ images: { likely: 4 } }), headers: new Headers() };
        };
        const likely = await mod.readLikelyBoxes({ id: "p1", type: "detection" });
        const classes = await mod.readLikelyBoxes({ id: "p1", type: "classification" });
        mod.drawLabels(host, null, "p1", [], 0);
        const empty = host.hidden;
        const mark = mod.labelsRow("none", "Not checked", 2, [{ text: "Show", onClick() {} }, { text: "Check", onClick() {} }]);
        mod.drawLabels(host, null, "p1", [mark], likely);
        const drawn = rows();
        host.querySelector(".labels-link button").click();
        return { asked, likely, classes, empty, drawn, review: filter.takeRequestedReview("p1"), hash: location.hash };
        """,
    )
    assert shown["asked"] == ["/api/projects/p1/types/detection/suggestions/summary"]
    assert shown["likely"] == 4 and shown["classes"] is None
    assert shown["empty"] is True  # nothing waits: no card
    # the row of the Likely boxes waiting, then the rows of the marks, with each of their links
    assert shown["drawn"] == [["ui.project.labels.likely_boxes", "4", 1], ["Not checked", "2", 2]]
    assert shown["review"]["segment"] == "review" and shown["hash"].endswith("/label")


def test_overview_draws_the_likely_boxes_and_the_marks_in_the_labels_card():
    # the wiring of the whole Overview, which does not run in Node
    summary = read_static("js", "components", "project-summary.js")
    assert "readLikelyBoxes(project)," in summary
    assert "markRows(marks, project, labelsRow), likelyBoxes)" in summary
    for language in ("en", "pt"):
        assert texts(language)["ui.project.labels.likely_boxes"]
