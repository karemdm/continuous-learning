from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "label", "label-nav.js")

SCREEN = """
const calls = [];
const log = (name) => (...args) => { calls.push([name, ...args]); };
globalThis.location = { hash: "" };
localStorage.setItem("cl.project", "p7");
const root = document.createElement("div");
const add = (id, tag = "div") => {
  const node = document.createElement(tag);
  node.setAttribute("id", id);
  root.append(node);
  return node;
};
for (const id of ["label-layout", "label-queue-panel", "label-note"]) add(id);
const s = {
  root,
  scope: { task: 3, job: 2 },
  scopeMemory: "label_scope.p7",
  filter: { kind: "to_label" },
  signal: liveSignal(),
  includeHeld: false,
  revealed: new Set(),
  queueOpen: false,
  summary: null,
  tab: "info",
  tabs: { current: () => s.tab, show: (name) => { s.tab = name; calls.push(["tabs.show", name]); } },
  picker: { focusSearch: log("picker.focusSearch"), setCurrent: log("picker.setCurrent") },
  rail: { setPressed: log("rail.setPressed"), setLabel: log("rail.setLabel") },
  queue: {
    items: ["a", "b", "c"].map((id) => ({ id })),
    at: 0,
    reveal: log("queue.reveal"),
    reload: log("queue.reload"),
    select(index) { calls.push(["queue.select", index]); },
    index() { return this.at; },
    indexOfId(id) { return this.items.findIndex((item) => item.id === id); },
    state: () => ({ total: s.queue.items.length }),
    current() { return this.items[this.at] ?? null; },
    move: async (step) => { calls.push(["queue.move", step]); return s.moves; },
  },
  moves: true,
};
"""


@needs_node
def test_go_to_selects_an_image_of_the_queue_only_when_it_is_elsewhere():
    calls = dom_run(
        MODULE,
        SCREEN
        + """
mod.goTo(s, "c");
mod.goTo(s, "a");
mod.goTo(s, "missing");
return calls;
""",
    )

    assert calls == [["queue.select", 2]]


@needs_node
def test_open_at_selects_the_place_or_the_one_before_it_when_the_list_got_shorter():
    calls = dom_run(
        MODULE,
        SCREEN
        + """
s.queue.itemAt = (index) => s.queue.items[index] ?? null;
s.queue.loadMore = async () => { calls.push(["queue.loadMore"]); };
await mod.openAt(s, 1);
await mod.openAt(s, 3);
return calls;
""",
    )

    assert calls == [
        ["queue.select", 1],
        ["queue.loadMore"],
        ["queue.select", 2],
    ]


@needs_node
def test_advance_keeps_quiet_when_there_is_a_next_image():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
await mod.advance(s);
const note = s.root.querySelector("#label-note");
return { calls, note: note.hidden !== true && note.textContent };
""",
    )

    assert shown["calls"] == [["queue.move", 1]]
    assert not shown["note"]


@needs_node
def test_advance_in_a_review_that_has_images_left_offers_to_reload_the_list():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
s.moves = false;
s.filter = { kind: "review", level: "likely" };
await mod.advance(s);
const note = s.root.querySelector("#label-note");
const button = note.querySelector("button");
const before = calls.length;
button.click();
return {
  hidden: note.hidden, text: note.textContent, endNote: s.endNote,
  label: button.textContent, reload: calls.slice(before),
};
""",
    )

    assert shown["hidden"] is False
    assert shown["text"].startswith("ui.review.end")
    assert shown["label"] == "ui.label.end.reload"
    assert shown["reload"] == [["queue.reload", {"kind": "review", "level": "likely"}]]


@needs_node
def test_go_to_job_and_change_scope_navigate_and_change_scope_is_remembered():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
mod.goToJob(s, 9);
const job = location.hash;
mod.changeScope(s, { task: 4, job: null });
const task = location.hash;
const kept = localStorage.getItem("cl.label_scope.p7");
mod.changeScope(s, { task: null, job: null });
return { job, task, kept, whole: location.hash, keptWhole: localStorage.getItem("cl.label_scope.p7") };
""",
    )

    assert shown["job"] == "#/p/p7/label/3/9"
    assert shown["task"] == "#/p/p7/label/4"
    assert shown["kept"] == "4"
    assert shown["whole"] == "#/p/p7/label"
    assert shown["keptWhole"] != "4"


@needs_node
def test_open_search_opens_the_classes_tab_first_and_passes_the_typed_letter():
    calls = dom_run(
        MODULE,
        SCREEN
        + """
mod.openSearch(s, "x");
mod.openSearch(s);
return calls;
""",
    )

    assert calls == [
        ["tabs.show", "classes"],
        ["picker.focusSearch", "x"],
        ["picker.focusSearch", ""],
    ]


@needs_node
def test_set_queue_open_shows_the_panel_remembers_the_choice_and_updates_the_rail():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
mod.setQueueOpen(s, true);
const panel = s.root.querySelector("#label-queue-panel");
const opened = { hidden: panel.hidden, layout: s.root.querySelector("#label-layout").dataset.queue,
  kept: localStorage.getItem("cl.label_queue"), open: s.queueOpen };
const openCalls = calls.splice(0);
mod.setQueueOpen(s, false);
return {
  opened, openCalls,
  closed: { hidden: panel.hidden, layout: s.root.querySelector("#label-layout").dataset.queue,
  kept: localStorage.getItem("cl.label_queue"), open: s.queueOpen },
  closeCalls: calls,
};
""",
    )

    assert shown["opened"] == {"hidden": False, "layout": "open", "kept": "open", "open": True}
    assert shown["openCalls"] == [
        ["rail.setPressed", "queue", True],
        ["rail.setLabel", "queue", "ui.label.queue.hide"],
        ["queue.reveal"],
    ]
    assert shown["closed"] == {"hidden": True, "layout": "closed", "kept": "closed", "open": False}
    assert shown["closeCalls"] == [
        ["rail.setPressed", "queue", False],
        ["rail.setLabel", "queue", "ui.label.queue.show"],
    ]


@needs_node
def test_load_suggestion_skips_an_image_kept_to_measure_and_keeps_none_when_there_is_no_suggestion():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
s.suggestions = { load: async (id, held) => { calls.push(["suggestions.load", id,
  held]); return { has_suggestion: false }; } };
add("label-current");
for (const id of ["label-clear", "label-undo", "label-redo"]) add(id, "button");
Object.assign(s, { project: { id: "p7", type: "classification" }, byId: new Map(),
  session: { canUndo: () => false, canRedo: () => false, cached: () => null },
  outline: { show: log("outline.show"), hide: log("outline.hide") }, info: { update: log("info.update") } });
const held = { id: "a", reference: { seen: false } };
await mod.loadSuggestion(s, held);
const image = { id: "b" };
s.queue.at = 1;
await mod.loadSuggestion(s, image);
return { calls: calls.filter((c) => c[0] === "suggestions.load"), open: s.openSuggestion ?? null,
  strip: root.querySelector("#label-current").textContent };
""",
    )

    assert shown["calls"] == [["suggestions.load", "b", False]]
    assert shown["open"] is None
    assert shown["strip"] == "ui.label.current.none"  # read with no suggestion: the image is said unlabeled
