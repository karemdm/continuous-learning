from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import STATIC_DIR, needs_node

MODULE = ("components", "data", "data-selection.js")
DATA = STATIC_DIR.joinpath("js", "components", "data").as_uri()

PAGE = """
const { createState } = await import("DATA_URL/data-state.js");
const calls = [];
const requests = [];
globalThis.CSS = { escape: (v) => String(v) };
globalThis.location = { hash: "#/p/p1/data" };
globalThis.history = { replaceState: (_a, _b, hash) => { location.hash = hash; } };
let jobs = [];
globalThis.fetch = async (url, init = {}) => {
  requests.push({ url: String(url), method: init.method ?? "GET" });
  const data = String(url).startsWith("/api/jobs") ? { jobs } : {};
  return { ok: true, status: 200, json: async () => data, headers: new Headers() };
};
const root = document.createElement("div");
for (const id of ["data-report", "data-search-input", "filters-chips", "filters-toggle",
  "filters-count",
  "data-loading", "data-empty", "data-empty-trash",
  "data-tabs", "data-library", "data-tasks", "data-curation", "data-map", "data-actions",
  "data-tab-tasks-count", "data-tab-images-count", "library-nomatch", "library-nomatch-text",
  "library-nomatch-action", "library-count", "select-all", "selection-count", "selection-bar",
    "selection-view", "selection-open",
  "selection-clear", "selection-remove", "selection-export", "selection-label",
  "selection-reserve", "selection-reserve-text", "selection-promote",
  "selection-promote-text", "selection-more", "selection-more-toggle", "selection-more-list",
  "data-project", "drop-project", "data-type-hint"]) {
  const node = document.createElement(id === "filters-chips" ? "ul" : "div");
  node.id = id;
  root.append(node);
}
const log = (name) => (...args) => { calls.push([name, ...args]); };
const project = { id: "p1", name: "Flowers", type: "classification", classes: [] };
const s = createState({ root, project, signal: new AbortController().signal });
s.info = { total: 4, loaded: 4, selected: 0, hasMore: false, loading: false, failed: false };
s.grid = { setScope: log("grid.setScope"), reload: async (...a) => { calls.push(["grid.reload", ...a]); },
  selectedImages: () => [], markNew: async (...a) => { calls.push(["grid.markNew", ...a]); },
  setClasses: log("grid.setClasses") };
s.filters = { set: log("filters.set"), announce: log("filters.announce"),
  setClasses: log("filters.setClasses") };
s.taskPanel = { setViewing: log("taskPanel.setViewing"),
  reload: async () => { calls.push(["taskPanel.reload"]); } };
s.scopeBar = { element: document.createElement("div"), set: log("scopeBar.set"), setTasks: () => false };
s.reviewFilter = { setCounts: log("reviewFilter.setCounts"), set: log("reviewFilter.set"),
  state: () => ({}) };
s.referenceBar = { reload: log("referenceBar.reload"), setActive: log("referenceBar.setActive"),
  setReviewing: () => {} };
s.progress = { hide: log("progress.hide"), update: log("progress.update") };
s.learn = { refresh: log("learn.refresh") };
s.inLabel = document.createElement("span");
const settle = async () => { for (let i = 0; i < 8; i++) { await tick(); } };
const asked = (part) => requests.some((r) => r.url.includes(part));
const toasts = document.createElement("div");
toasts.id = "toasts";
document.body.append(toasts);
const trash = document.createElement("button");
trash.id = "data-trash";
root.append(trash);
const sent = [];
globalThis.fetch = async (url, init = {}) => {
  const body = init.body ? JSON.parse(init.body) : null;
  requests.push({ url: String(url), method: init.method ?? "GET", body });
  sent.push({ url: String(url), method: init.method ?? "GET", body });
  const data = String(url).includes("/images") ? { ids: body.ids, removed: body.ids } : {};
  return { ok: true, status: 200, json: async () => data, headers: new Headers() };
};
Object.assign(s.grid, {
  selectedIds: () => ["i1", "i2"], clearSelection: () => calls.push(["grid.clearSelection"]),
  selectAll: () => calls.push(["grid.selectAll"]), removeIds: (ids) => calls.push(["grid.removeIds", ids]),
  state: () => ({ loaded: 2, total: 2 }), activeIndex: () => 0, focusIndex: () => {},
});
s.project = { ...s.project, name: "Flowers" };
mod.wireSelection(s);
const dialog = () => document.querySelector("dialog");
const button = (label) => dialog().querySelectorAll("button").find((b) => b.textContent === label);
const click = (id) => root.querySelector(`#${id}`).click();
""".replace("DATA_URL", DATA)


@needs_node
def test_select_all_shown_only_selects_and_the_selection_bar_clears():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        s.info = { ...s.info, loaded: 4, selected: 1 };
        click("select-all");
        click("selection-clear");
        return calls.filter((c) => c[0].startsWith("grid.") && c[0] !== "grid.reload").map((c) => c[0]);
        """,
    )
    assert shown == ["grid.selectAll", "grid.clearSelection"]


@needs_node
def test_removing_images_moves_them_to_the_trash_and_refreshes_the_chips():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        click("selection-remove");
        const confirmLabel = dialog().querySelector(".btn-danger").textContent;
        const hints = dialog().textContent;
        dialog().querySelector(".btn-danger").click();
        await settle();
        return { confirmLabel, hints: [hints.includes("ui.data.remove.mode_trash_hint"),
          hints.includes("ui.data.remove.mode_good_hint")],
                 sent: sent.map((r) => [r.method, r.url, r.body]),
                   removed: calls.find((c) => c[0] === "grid.removeIds")[1],
                 names: calls.map((c) => c[0]), summary: asked("/labels/summary"), marks: asked("/marks") };
        """,
    )
    assert shown["confirmLabel"] == "ui.data.remove.confirm_trash"
    assert shown["hints"] == [True, True]
    assert shown["sent"][0] == ["POST", "/api/projects/p1/images/trash", {"ids": ["i1", "i2"]}]
    assert shown["removed"] == ["i1", "i2"]
    assert shown["summary"] is True
    for step in ("taskPanel.reload", "referenceBar.reload", "learn.refresh"):
        assert step in shown["names"]


@needs_node
def test_choosing_to_delete_for_good_changes_the_button_and_the_request():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        click("selection-remove");
        const good = dialog().querySelector("#remove-mode-good");
        good.checked = true;
        dialog().querySelector(".form").dispatchEvent(new Event("change", { bubbles: true }));
        const label = dialog().querySelector(".btn-danger").textContent;
        dialog().querySelector(".btn-danger").click();
        await settle();
        const undo = toasts.textContent.includes("ui.label.undo");
        return { label, sent: sent.map((r) => [r.method, r.url, r.body]), undo };
        """,
    )
    assert shown["label"] == "ui.data.remove.confirm_good" and shown["undo"] is False
    assert shown["sent"][0] == ["DELETE", "/api/projects/p1/images?purge=true", {"ids": ["i1", "i2"]}]


@needs_node
def test_a_selection_over_the_limit_of_a_call_goes_to_the_trash_in_pieces():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const many = Array.from({ length: 10001 }, (_, i) => `i${i}`);
        s.grid.selectedIds = () => many;
        click("selection-remove");
        dialog().querySelector(".btn-danger").click();
        await settle();
        return { sent: sent.filter((r) => r.body).map((r) => [r.url, r.body.ids.length]),
                 removed: calls.find((c) => c[0] === "grid.removeIds")[1].length, toast: toasts.textContent };
        """,
    )
    trash = "/api/projects/p1/images/trash"
    assert shown["sent"][:2] == [[trash, 10000], [trash, 1]]
    assert shown["removed"] == 10001
    assert "ui.data.trash.moved" in shown["toast"]


@needs_node
def test_the_toast_of_a_move_to_the_trash_offers_undo_that_restores_those_images():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        click("selection-remove");
        dialog().querySelector(".btn-danger").click();
        await settle();
        const undo = toasts.querySelector(".toast button");
        const label = undo.textContent;
        undo.click();
        await settle();
        const back = sent.filter((r) => r.url.endsWith("/trash/restore")).map((r) => r.body.ids);
        const reloaded = calls.some((c) => c[0] === "grid.reload");
        return { label, back, reloaded, toast: toasts.textContent };
        """,
    )
    assert shown["label"] == "ui.label.undo"
    assert shown["back"] == [["i1", "i2"]] and shown["reloaded"] is True
    assert "ui.data.trash.restored" in shown["toast"]


@needs_node
def test_using_references_as_examples_reads_the_chips_and_the_review_counts_again():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        s.grid.readSelected = async () => [{ id: "i1", label: null, boxes: 0, reference: { seen: false } }];
        globalThis.fetch = async (url, init = {}) => {
          requests.push({ url: String(url), method: init.method ?? "GET" });
          const data = String(url).endsWith("/labels/promote") ? { updated: ["i1"], boxes: 0 } : {};
          return { ok: true, status: 200, json: async () => data, headers: new Headers() };
        };
        click("selection-promote");
        await settle();
        dialog().querySelector(".btn-primary").click();
        await settle();
        return { marks: asked("/marks"), summary: asked("/labels/summary"), names: calls.map((c) => c[0]) };
        """,
    )
    assert shown["marks"] is True and shown["summary"] is True
    assert "grid.reload" in shown["names"] and "referenceBar.reload" in shown["names"]


@needs_node
def test_the_select_all_button_takes_the_images_shown_or_every_match():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        s.grid.selectMatching = () => calls.push(["grid.selectMatching"]);
        const all = root.querySelector("#select-all");
        all.dataset.mode = "shown";
        all.click();
        all.dataset.mode = "matching";
        all.click();
        return calls.filter((c) => c[0].startsWith("grid.")).map((c) => c[0]);
        """,
    )
    assert shown == ["grid.selectAll", "grid.selectMatching"]


@needs_node
def test_open_in_label_asks_label_for_the_selected_image_and_keeps_the_place():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const { takePlace } = await import("DATA_URL/data-return.js");
        const { takeRequestedReview } = await import("DATA_URL/../../shell/image-filter.js");
        Object.assign(s.grid, { selectedIds: () => ["i2"], selectedImages: () => [{ id: "i2", task: 3 }],
          indexOf: (id) => (id === "i2" ? 7 : -1) });
        click("selection-open");
        const place = takePlace("p1");
        return { image: takeRequestedReview("p1").imageId, kept: place.imageId, index: place.index };
        """.replace("DATA_URL", DATA),
    )
    assert shown == {"image": "i2", "kept": "i2", "index": 7}


@needs_node
def test_view_shows_the_selected_image_in_the_viewer():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        globalThis.Image = class {
          constructor() {
            return Object.assign(document.createElement("img"), { decode: () => new Promise(() => {}) });
          }
        };
        globalThis.fetch = async (url) => ({ ok: true, status: 200, headers: new Headers(),
          json: async () => ({ tags: [], annotations: [], flags: [] }) });
        const image = { id: "i2", name: "rose.jpg", task: 3, url: "/i2.jpg" };
        Object.assign(s.grid, { selectedIds: () => ["i2"], selectedImages: () => [image],
          indexOf: (id) => (id === "i2" ? 7 : -1), imageAt: (index) => (index === 7 ? image : null),
          loadAt: async () => true, state: () => ({ loaded: 8, total: 8 }) });
        s.classes = [];
        s.flagCounts = {};
        click("selection-view");
        await settle();
        const box = document.querySelector("dialog.lightbox");
        return { open: box !== null, title: box?.querySelector(".lightbox-title").textContent };
        """,
    )
    assert shown == {"open": True, "title": "rose.jpg"}
