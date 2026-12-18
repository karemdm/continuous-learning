from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "curation", "curation-search.js")

PAGE = """
const answers = [];
globalThis.fetch = async (url) => {
  answers.push(String(url));
  return { ok: true, status: 200, json: async () => ({ options: [], default: null }),
    headers: new Headers() };
};
const fake = (text) => {
  const log = { reset: 0 };
  return { log, search: { text: () => text, reset: () => { log.reset += 1; }, say: () => {} } };
};
"""


@needs_node
def test_the_source_of_a_search_selection_names_the_text():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        return { source: mod.searchSource("red flower"), other: mod.searchSource("night") };
        """,
    )
    assert shown == {"source": "ui.text_search.source", "other": "ui.text_search.source"}


@needs_node
def test_another_source_makes_the_search_box_let_go_of_its_text():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const typed = fake("red flower");
        mod.leaveSearch({ search: typed.search }, "Cluster 3");
        const same = fake("red flower");
        mod.leaveSearch({ search: same.search }, mod.searchSource("red flower"));
        const empty = fake("");
        mod.leaveSearch({ search: empty.search }, "Cluster 3");
        return { typed: typed.log.reset, same: same.log.reset, empty: empty.log.reset };
        """,
    )
    assert shown == {"typed": 1, "same": 0, "empty": 0}


@needs_node
def test_creating_the_search_gives_a_box_for_the_project_and_reads_its_backbones():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const s = { project: { id: "p9" }, signal: null, ids: [], source: "" };
        const search = mod.createCurationSearch(s, async () => {});
        await tick();
        await tick();
        return { input: search.element.querySelector("input").getAttribute("id"), text: search.text(),
                 urls: answers };
        """,
    )
    assert shown["input"] == "cur-text-input"
    assert shown["text"] == ""
    assert shown["urls"] == ["/api/projects/p9/search/text/options"]


@needs_node
def test_only_the_best_matches_of_a_search_become_the_selection():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const ranked = Array.from({ length: 30 }, (_, index) => `i${index}`);
        const s = { ids: ranked, search: fake("").search };
        const chosen = [];
        await mod.showResults(s, async (ids) => chosen.push(...ids), ranked, "red flower");
        return { count: chosen.length, first: chosen[0], last: chosen.at(-1), top: mod.TOP_MATCHES };
        """,
    )
    assert shown == {"count": 20, "first": "i0", "last": "i19", "top": 20}
