# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "curation", "curation-excluded.js")

# a page of two images of a list of 120 excluded images
PAGE = """
const calls = [];
const act = { restore: (ids) => calls.push(["restore", ids]), excludedPage: (step) => calls.push(["page", step]) };
const items = [{ id: "a", name: "a.png" }, { id: "b", name: "b.png" }];
const state = (excluded, view = { offset: 0, chosen: new Set(), every: false }) => ({ parts: { excluded }, excludedView: view });
const tickBox = (root, index, on = true) => {
  const box = root.querySelectorAll(".cur-row-pick input")[index];
  box.checked = on;
  box.dispatchEvent(new Event("change", { bubbles: true }));
};
const restoreButton = (root) => root.querySelector(".cur-excluded-head .btn-sm");
"""


@needs_node
def test_the_excluded_list_shows_the_page_with_its_ticks_and_its_pager():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const root = mod.drawExcluded(state({ total: 120, items }), act);
        const restore = restoreButton(root);
        const before = { disabled: restore.disabled, text: restore.textContent };
        tickBox(root, 1);
        root.querySelectorAll(".pager button")[1].click();
        return { names: root.querySelectorAll(".cur-row-name").map((n) => n.textContent),
                 src: root.querySelector("img").getAttribute("src"), before,
                 after: restore.disabled, summary: root.querySelector("[role=status]").textContent,
                 pager: root.querySelector(".pager").hidden, calls };
        """,
    )
    assert shown["names"] == ["a.png", "b.png"]
    assert shown["src"] == "/api/images/a/thumb"
    assert shown["before"] == {"disabled": True, "text": "ui.curation.restore"}
    assert shown["after"] is False and "ui.curation.excluded_list.selected" in shown["summary"]
    assert shown["pager"] is False and shown["calls"] == [["page", 1]]


@needs_node
def test_select_all_then_every_image_restores_the_whole_list_of_the_scope():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const view = { offset: 0, chosen: new Set(), every: false };
        const root = mod.drawExcluded(state({ total: 120, items }, view), act);
        const all = root.querySelector(".cur-excluded-all input");
        all.checked = true;
        all.dispatchEvent(new Event("change", { bubbles: true }));
        const every = root.querySelector(".cur-excluded-head .btn-link");
        const offered = !every.hidden;
        every.click();
        const ticks = root.querySelectorAll(".cur-row-pick input").map((box) => box.checked);
        restoreButton(root).click();
        return { offered, ticks, hidden: every.hidden, calls, left: [view.chosen.size, view.every] };
        """,
    )
    assert shown["offered"] is True and shown["hidden"] is True
    assert shown["ticks"] == [True, True]
    assert shown["calls"] == [["restore", None]]  # null: every excluded image of the scope
    assert shown["left"] == [0, False]


@needs_node
def test_unticking_one_of_the_whole_list_keeps_the_rest_of_the_page():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const view = { offset: 0, chosen: new Set(), every: true };
        const root = mod.drawExcluded(state({ total: 120, items }, view), act);
        tickBox(root, 0, false);
        restoreButton(root).click();
        return calls;
        """,
    )
    assert shown == [["restore", ["b"]]]


@needs_node
def test_ticking_every_image_of_a_short_list_restores_the_whole_list():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const view = { offset: 0, chosen: new Set(["a", "b"]), every: false };
        return [mod.restoreChoice(view, 2), mod.restoreChoice(view, 120), mod.restoreChoice({ chosen: new Set(), every: false }, 0)];
        """,
    )
    assert shown == [None, ["a", "b"], []]


@needs_node
def test_an_empty_or_unreadable_list_says_so():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        return [mod.drawExcluded(state({ total: 0, items: [] }), act).textContent, mod.drawExcluded(state(null), act).textContent];
        """,
    )
    assert shown == ["ui.curation.none_excluded", "ui.curation.unavailable"]


@needs_node
def test_a_page_left_empty_after_a_restore_shows_the_last_page():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const asked = [];
        globalThis.fetch = async (url) => {
          const query = new URL(String(url), "http://x").searchParams;
          asked.push([query.get("offset"), query.get("task")]);
          const offset = Number(query.get("offset"));
          const body = { total: 60, items: offset < 60 ? [{ id: "x", name: "x.png" }] : [] };
          return { ok: true, status: 200, json: async () => body, headers: new Headers() };
        };
        const s = { project: { id: "p1", type: "classification" }, task: 2, excludedView: { offset: 100, chosen: new Set(), every: false } };
        const page = await mod.readExcluded(s);
        return { asked, offset: s.excludedView.offset, items: page.items.length };
        """,
    )
    assert shown == {"asked": [["100", "2"], ["50", "2"]], "offset": 50, "items": 1}


@needs_node
def test_turning_a_page_reads_the_next_page_of_the_scope_and_draws():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const asked = [];
        globalThis.fetch = async (url) => {
          const query = new URL(String(url), "http://x").searchParams;
          asked.push(query.get("offset"));
          return { ok: true, status: 200, json: async () => ({ total: 120, items }), headers: new Headers() };
        };
        const s = { project: { id: "p1", type: "classification" }, task: null, parts: {}, excludedView: { offset: 0, chosen: new Set(), every: false } };
        let painted = 0;
        await mod.turnExcluded(s, 1, () => { painted += 1; });
        const reading = mod.reloadExcluded(s, () => { painted += 1; });
        s.task = 3;  // the scope changed while it read: that reading does not draw
        await reading;
        return { asked, offset: s.excludedView.offset, total: s.parts.excluded.total, painted };
        """,
    )
    assert shown == {"asked": ["50", "50"], "offset": 50, "total": 120, "painted": 1}
