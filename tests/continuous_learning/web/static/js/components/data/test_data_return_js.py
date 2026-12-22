from typing import Any, cast

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "data", "data-return.js")

PAGE = """
globalThis.location = { hash: "#/p/p1/data" };
globalThis.history = { replaceState: (_a, _b, hash) => { location.hash = hash; } };
globalThis.requestAnimationFrame = (done) => setTimeout(done, 0);
window.requestAnimationFrame = globalThis.requestAnimationFrame;
const calls = [];
const log = (name) => (...args) => { calls.push([name, ...args]); };
const images = ["i0", "i1", "i2", "i3"].map((id) => ({ id, task: 1 }));
const grid = {
  indexOf: (id) => images.findIndex((image) => image.id === id),
  imageAt: (index) => images[index] ?? null,
  loadAt: async (index) => index < images.length,
  setScope: log("grid.setScope"), selectAll: log("grid.selectAll"), reveal: log("grid.reveal"),
};
const state = () => ({
  project: { id: "p1", type: "detection" },
  classes: [{ id: "c1" }],
  filter: { kind: "labeled", classIds: ["c1"], level: null, includeReference: false },
  tags: { names: ["sunny"], mode: "any" }, nameText: "dog", viewId: null, ids: [], showReference: false,
  order: { key: "added", descending: false },
  marks: { flagged: false, checked: null, issues: false, notes: false },
  scope: { task: 1, job: 2 }, tab: "tasks", grid, signal: new AbortController().signal,
  filters: { set: log("filters.set") }, reviewFilter: { set: log("reviewFilter.set") },
  tagFilter: { set: log("tagFilter.set") }, imageSearch: { set: log("imageSearch.set") },
  search: { showName: log("search.showName") },
  taskPanel: { setViewing: log("taskPanel.setViewing") }, scopeBar: { set: log("scopeBar.set") },
});
"""


@needs_node
def test_the_place_is_taken_once_and_only_for_its_project() -> None:
    shown = dom_run(
        MODULE,
        PAGE
        + """
        mod.keepPlace(state(), images[2]);
        const other = mod.takePlace("p2");
        mod.keepPlace(state(), images[2]);
        const first = mod.takePlace("p1");
        return { other, again: mod.takePlace("p1"), index: first.index, image: first.imageId,
                 kind: first.filter.kind, search: first.filter.search, scope: first.scope };
        """,
    )
    assert shown == {
        "other": None,
        "again": None,
        "index": 2,
        "image": "i2",
        "kind": "labeled",
        "search": "dog",
        "scope": {"task": 1, "job": 2},
    }


@needs_node
def test_putting_the_place_back_restores_the_filters_and_the_job() -> None:
    shown = dom_run(
        MODULE,
        PAGE
        + """
        mod.keepPlace(state(), images[1]);
        const s = { ...state(), filter: { kind: "all", classIds: [] }, tags: { names: [], mode: "any" },
                    nameText: "", scope: { task: null, job: null } };
        mod.putPlace(s, mod.takePlace("p1"));
        return { tab: s.tab, kind: s.filter.kind, tags: s.tags.names, search: s.nameText, scope: s.scope,
                 hash: location.hash, viewing: calls.find((call) => call[0] === "taskPanel.setViewing")[1] };
        """,
    )
    shown = cast(dict[str, Any], shown)
    assert shown["tab"] == "images"
    assert shown["kind"] == "labeled"
    assert shown["tags"] == ["sunny"]
    assert shown["search"] == "dog"
    assert shown["scope"] == shown["viewing"] == {"task": 1, "job": 2}
    assert "segment=labeled" in shown["hash"]


@needs_node
def test_the_image_comes_back_selected_and_in_view_even_when_the_list_moved() -> None:
    shown = dom_run(
        MODULE,
        PAGE
        + """
        mod.keepPlace(state(), images[3]);
        const place = mod.takePlace("p1");
        images.splice(0, 1);  // an image left the list meanwhile: i3 is now third
        await mod.revealPlace(state(), place);
        const moved = calls.slice();
        calls.length = 0;
        await mod.revealPlace(state(), { ...place, imageId: "gone" });
        return { moved, gone: calls };
        """,
    )
    assert shown == {"moved": [["grid.selectAll", ["i3"]], ["grid.reveal", 2]], "gone": []}
