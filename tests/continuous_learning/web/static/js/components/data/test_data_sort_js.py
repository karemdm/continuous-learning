from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

from continuous_learning.web.pages import STATIC_DIR

SETUP = """
globalThis.location = { hash: "#/p/p0001/data?segment=labeled" };
const steps = [];
globalThis.history = { pushState: (_a, _b, hash) => { steps.push(hash); location.hash = hash; } };
const root = document.createElement("div");
const box = document.createElement("div");
box.id = "data-sort";
const menu = document.createElement("select");
menu.id = "data-sort-by";
const flip = document.createElement("button");
flip.id = "data-sort-dir";
box.append(menu, flip);
root.append(box);
const scopes = [];
const s = {
  q: (selector) => root.querySelector(selector), filter: { kind: "labeled", classIds: [] },
  order: { key: "added", descending: false }, scope: { task: null, job: null },
  project: { type: "classification" }, ids: [], tags: { names: [], mode: "any" }, nameText: "",
  marks: { flagged: false, checked: null, issues: false, notes: false },
  grid: { setScope: (next) => scopes.push(next) },
};
mod.wireSort(s);
"""


@needs_node
def test_a_new_order_is_a_step_of_the_history_and_the_grid_asks_the_server_for_it():
    shown = dom_run(
        ("components", "data", "data-sort.js"),
        SETUP
        + """
        const first = flip.textContent;
        menu.value = "bytes";
        menu.dispatchEvent(new Event("change"));
        const largest = { hash: location.hash, arrow: flip.textContent, query: scopes.at(-1) };
        flip.dispatchEvent(new Event("click"));
        return { first, largest, flipped: location.hash, query: scopes.at(-1), steps: steps.length };
        """,
    )
    assert shown["first"] == "↑"
    assert shown["largest"]["hash"] == "#/p/p0001/data?segment=labeled&sort=bytes&dir=desc"
    assert shown["largest"]["arrow"] == "↓"
    assert shown["largest"]["query"]["order_by"] == "bytes"
    assert shown["largest"]["query"]["descending"] == "true"
    assert shown["flipped"] == "#/p/p0001/data?segment=labeled&sort=bytes"
    assert shown["query"]["descending"] == "false" and shown["steps"] == 2


@needs_node
def test_the_sort_hides_while_the_suggestions_to_review_keep_their_own_order():
    shown = dom_run(
        ("components", "data", "data-sort.js"),
        SETUP
        + """
        const before = box.hidden;
        s.filter = { kind: "review", classIds: [] };
        mod.paintSort(s);
        return [before, box.hidden];
        """,
    )
    assert shown == [False, True]


def test_the_direction_button_is_the_icon_button_of_the_other_toolbars_not_a_small_one():
    page = (STATIC_DIR.parent / "templates" / "index.html").read_text(encoding="utf-8")
    assert 'class="btn btn-secondary btn-icon" id="data-sort-dir"' in page
