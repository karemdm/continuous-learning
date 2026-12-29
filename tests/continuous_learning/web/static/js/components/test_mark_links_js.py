# ruff: noqa: E501 (lines of JavaScript)
import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import STATIC_DIR, needs_node, read_static

MODULE = ("components", "mark-links.js")
FILTER_URL = json.dumps(STATIC_DIR.joinpath("js", "shell", "image-filter.js").as_uri())
FLAGS_URL = json.dumps(STATIC_DIR.joinpath("js", "components", "image-flags.js").as_uri())

LINKS = (
    """
globalThis.location = { hash: "" };
const requests = [];
let total = 3;
globalThis.fetch = async (url) => {
  requests.push(String(url));
  return { ok: true, status: 200, json: async () => ({ total }), headers: new Headers() };
};
const filters = await import("""
    + FILTER_URL
    + """);
const project = { id: "p1", type: "classification" };
"""
)


@needs_node
def test_the_overview_rows_open_the_grid_filtered_by_the_flag_or_the_check():
    shown = dom_run(
        MODULE,
        LINKS
        + """
        const row = (kind, name, count, link, help) => ({ name, count, help, links: [link].flat() });
        const rows = mod.markRows({ flagged: 2, not_checked: 5, open_notes: 3 }, project, row);
        const out = { names: rows.map((r) => [r.name, r.count, r.links.length]), none: mod.markRows(null, project, row).length,
          quiet: mod.markRows({ flagged: 0, not_checked: 0, open_notes: 0 }, project, row).length };
        rows[0].links[0].onClick();
        out.notChecked = filters.takeRequestedFilter("p1");
        rows[1].links[0].onClick();
        out.flagged = filters.takeRequestedFilter("p1");
        rows[2].links[0].onClick();
        out.notes = filters.takeRequestedFilter("p1");
        out.help = rows.map((r) => r.help);
        rows[0].links[1].onClick();
        out.check = filters.takeRequestedReview("p1");
        return out;
        """,
    )
    assert shown["names"] == [
        ["ui.project.labels.not_checked", 5, 2],
        ["ui.project.labels.flagged", 2, 1],
        ["ui.project.labels.notes", 3, 1],
    ]
    assert shown["none"] == 0 and shown["quiet"] == 0
    assert shown["notChecked"] == {"kind": "labeled", "classIds": [], "marks": {"checked": False}}
    assert shown["flagged"] == {"kind": "all", "classIds": [], "marks": {"flagged": True}}
    assert shown["notes"] == {"kind": "all", "classIds": [], "marks": {"notes": True}}
    assert shown["help"] == [
        "ui.project.labels.not_checked_help",
        "ui.project.labels.flagged_help",
        "ui.project.labels.notes_help",
    ]
    assert shown["check"]["check"] == "all"


@needs_node
def test_evaluate_counts_the_flagged_images_kept_to_measure_and_links_them_to_the_grid():
    shown = dom_run(
        MODULE,
        LINKS
        + """
        const line = document.createElement("p");
        await mod.drawFlaggedReference(line, project);
        const drawn = [line.hidden, line.querySelector("span:not(.mark-line-icon)")?.textContent ?? line.textContent];
        line.querySelector("button").click();
        const asked = filters.takeRequestedFilter("p1");
        total = 0;
        await mod.drawFlaggedReference(line, project);
        const flags = await import("""
        + FLAGS_URL
        + """);
        return { drawn, asked, empty: [line.hidden, line.childNodes.length], requests,
          query: flags.markQuery({ flagged: true, checked: false, issues: true, notes: true }) };
        """,
    )
    assert shown["drawn"][0] is False
    assert shown["asked"] == {"kind": "all", "classIds": [], "marks": {"flagged": True}}
    assert shown["empty"] == [True, 0]
    assert (
        shown["requests"][0]
        == "/api/projects/p1/images?role=measure&flagged=true&limit=1&type=classification"
    )
    assert shown["query"] == {
        "flagged": "true",
        "checked": "false",
        "geometry_issues": "true",
        "open_notes": "true",
    }


def test_overview_evaluate_and_data_wire_the_flags_and_checks():
    summary = read_static("js", "components", "project-summary.js")
    assert "markRows(marks, project, labelsRow)" in summary
    assert "readMarks(project.id, project.type)" in summary
    assert "drawFlaggedReference(flagLine, project);" in read_static("js", "pages", "evaluate.js")
    state = read_static("js", "components", "data", "data-state.js")
    assert 'issues: takeFlag("issues", "1"), notes: notesAsked },' in state
    build = read_static("js", "components", "data", "data-build.js")
    assert "...referenceQuery(s), ...markQuery(s.marks), ...idsQuery(s.ids, s.region) }," in build
