# ruff: noqa: E501 (lines of JavaScript)
import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node, read_static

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
def test_the_overview_labels_card_is_a_three_column_grid_without_its_own_legend():
    shown = dom_run(
        MODULE,
        CARD
        + """
        mod.drawLabels(host, review, "p1");
        const cells = host.querySelector(".labels-row").children.map((cell) => cell.className);
        return { cells, legend: host.querySelector(".provenance-legend") };
        """,
    )
    assert shown["legend"] is None  # no icon on any row: every name starts at the same x
    assert shown["cells"] == ["labels-name", "labels-count num", "labels-link"]
    css = read_static("css", "projects.css")
    # one grid for the whole list: every row is a subgrid, so the counts and links of all the rows line up
    assert ".labels-list { display: grid; grid-template-columns: minmax(0, 24rem) auto auto; " in css
    assert ".labels-row { display: grid; grid-column: 1 / -1; grid-template-columns: subgrid;" in css
    assert ".labels-link { grid-column: 1 / -1;" in css  # under the name on a phone


@needs_node
def test_before_the_first_learning_the_card_has_no_rows_of_suggestions_that_are_all_zero():
    shown = dom_run(
        MODULE,
        CARD
        + """
        mod.drawLabels(host, { ...review, to_review: 0, likely: 0, uncertain: 0 }, "p1", [], false);
        const before = rows().map((row) => row[0]);
        const levels = host.querySelector(".labels-levels");
        mod.drawLabels(host, review, "p1", [], true);
        return [before, levels, rows().map((row) => row[0])];
        """,
    )
    assert shown == [
        ["ui.project.labels.person", "ui.status.to_label"],
        None,
        ["ui.project.labels.person", "ui.project.labels.suggestions", "ui.status.to_label"],
    ]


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
def test_the_card_without_review_counts_shows_only_the_marks_and_none_when_nothing_waits():
    shown = dom_run(
        MODULE,
        CARD
        + """
        mod.drawLabels(host, null, "p1", []);
        const empty = host.hidden;
        const mark = mod.labelsRow("Not checked", 2, [{ text: "Show", onClick() {} }, { text: "Check", onClick() {} }]);
        mod.drawLabels(host, null, "p1", [mark]);
        return { empty, drawn: rows() };
        """,
    )
    assert shown["empty"] is True
    assert shown["drawn"] == [["Not checked", "2", 2]]


def test_overview_gives_every_type_the_review_rows_of_the_summary():
    # the wiring of the whole Overview, which does not run in Node
    summary = read_static("js", "components", "project-summary.js")
    assert "const waiting = summary.suggestions ?? null;" in summary
    assert "images > 0 ? markRows(marks, project, labelsRow) : []" in summary  # no card for an empty project
