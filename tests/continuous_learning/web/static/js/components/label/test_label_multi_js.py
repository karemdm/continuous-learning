# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "label", "label-multi.js")

SCREEN = r"""
globalThis.CSS = { escape: (v) => String(v) };
const toasts = document.createElement("div");
toasts.setAttribute("id", "toasts");
document.body.append(toasts);
const strip = (n) => n.textContent.trim().replace(/^ui\.toast\.\w+ /, "");
const toastTexts = () => toasts.querySelectorAll(".toast-message").map(strip);
const calls = [];
const log = (name) => (...args) => { calls.push([name, ...args]); };
const requests = [];
globalThis.fetch = async (url, init) => {
  requests.push({ url, body: init?.body ? JSON.parse(init.body) : null });
  return { ok: true, status: 201, json: async () => ({ id: "c9", name: "Ice", color: "#0000ff" }),
  headers: new Headers() };
};
const root = document.createElement("div");
for (const id of ["label-current"]) {
  const node = document.createElement("div");
  node.setAttribute("id", id);
  root.append(node);
}
for (const id of ["label-clear", "label-undo", "label-redo", "label-none"]) {
  const node = document.createElement("button");
  node.setAttribute("id", id);
  root.append(node);
}
const classes = [{ id: "c1", name: "Snow", color: "#112233" }, { id: "c2", name: "Rock", color: "#445566" }];
const queue = {
  items: [{ id: "i1", name: "one.jpg", width: 10, height: 10 }, { id: "i2", name: "two.jpg", width: 10,
  height: 10 }],
  at: 0,
  current() { return this.items[this.at] ?? null; },
  index() { return this.at; },
  indexOfId(id) { return this.items.findIndex((item) => item.id === id); },
  state() { return { total: this.items.length }; },
  setLabel(id, label) { this.items[this.indexOfId(id)].label = label; calls.push(["queue.setLabel", id,
  label]); },
  update(id, patch) { Object.assign(this.items[this.indexOfId(id)], patch); calls.push(["queue.update",
  id, patch]); },
  move: async (step) => { calls.push(["queue.move", step]); return true; },
  select: log("queue.select"),
  setClasses: log("queue.setClasses"),
};
const s = {
  root,
  base: "/api/projects/p1",
  project: { id: "p1", type: "classification", multi_label: true },
  multi: true,
  scope: null,
  signal: liveSignal(),
  classes,
  classIds: [],
  byId: new Map(classes.map((c) => [c.id, c])),
  filter: { kind: "to_label" },
  summary: { total_images: 2, labeled: 0, unlabeled: 2, per_class: {} },
  autoAdvance: false,
  revealed: new Set(),
  answered: new Map(),
  openSuggestion: null,
  queue,
  progress: { update: log("progress.update"), setClasses: log("progress.setClasses") },
  picker: { setCounts: log("picker.setCounts"), setCurrent: log("picker.setCurrent"),
    setRecent: log("picker.setRecent"), setClasses: log("picker.setClasses") },
  filters: { setClasses: log("filters.setClasses") },
  suggestions: { forget: log("suggestions.forget") },
  session: {
    canUndo: () => false,
    canRedo: () => false,
    cached: () => null,
    changes: () => 0,
    answer: async (...args) => { calls.push(["session.answer", ...args]); return s.outcome; },
    writeSet: async (...args) => { calls.push(["session.writeSet", ...args]); return s.outcome; },
    undo: async () => s.undone,
    redo: async () => s.redone,
  },
  outline: { show: log("outline.show"), hide: log("outline.hide") },
  info: { update: log("info.update") },
  reviewFilter: { setNewer: log("reviewFilter.setNewer") },
  legend: { element: document.createElement("div") },
  outcome: { status: "ok", label: { classes: ["c1"], source: "human", rev: 3 } },
};
const writes = () => calls.filter((c) => c[0] === "session.writeSet").map((c) => c.slice(1));
"""


@needs_node
def test_a_class_is_added_to_the_set_or_taken_out_and_the_whole_set_is_sent():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
mod.toggleClass(s, classes[0], "key");
await tick();
mod.toggleClass(s, classes[1], "click");
await tick();
const both = { label: s.queue.items[0].label, counts: s.summary.per_class, labeled: s.summary.labeled };
mod.toggleClass(s, classes[0], "key");
await tick();
return { writes: writes(), both, after: s.queue.items[0].label.classes, recent: s.recent,
  multi: [mod.isMultiLabel(s.project), mod.isMultiLabel({ type: "classification" }), mod.isMultiLabel({ type: "anomaly", multi_label: true })],
  pressed: s.root.querySelector("#label-none").getAttribute("aria-pressed") };
""",
    )

    assert shown["writes"] == [["i1", ["c1"], "key"], ["i1", ["c1", "c2"], "click"], ["i1", ["c2"], "key"]]
    assert shown["both"]["label"]["classes"] == ["c1", "c2"] and shown["both"]["label"]["class_id"] == "c1"
    assert shown["both"]["counts"] == {"c1": 1, "c2": 1} and shown["both"]["labeled"] == 1  # counted once
    assert shown["after"] == ["c2"] and shown["recent"] == ["c1", "c2"]
    assert shown["multi"] == [True, False, False]
    assert shown["pressed"] == "false"


@needs_node
def test_none_of_these_labels_the_image_with_no_class():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
mod.markNone(s, "click");
await tick();
const none = { label: s.queue.items[0].label, labeled: s.summary.labeled, pressed: s.root.querySelector("#label-none").getAttribute("aria-pressed"),
  strip: s.root.querySelector("#label-current").textContent };
mod.markNone(s, "key");  // already none of these: nothing to send
await tick();
return { writes: writes(), none };
""",
    )

    assert shown["writes"] == [["i1", [], "click"]]
    assert shown["none"]["label"]["classes"] == [] and shown["none"]["labeled"] == 1
    assert shown["none"]["pressed"] == "true" and "ui.label.none_of_these" in shown["none"]["strip"]


@needs_node
def test_none_of_these_in_the_review_says_so_with_undo():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
s.filter = { kind: "review" };
s.queue.remove = (id) => ({ index: s.queue.indexOfId(id), wasCurrent: false });
s.summary.review = { total: 2, levels: {} };
s.outcome = { status: "ok", label: { classes: [], source: "human", rev: 1 } };
mod.markNone(s, "click");
await tick();
const none = toastTexts();
s.queue.at = 1;
s.outcome = { status: "ok", label: { classes: ["c1", "c2"], source: "human", rev: 1 } };
mod.commitSet(s, s.queue.current(), ["c1", "c2"], "key");
await tick();
const undo = toasts.querySelectorAll(".toast button").map((b) => b.textContent);
return { none, both: toastTexts(), left: s.answered.size, undo };
""",
    )

    assert shown["none"] == ["ui.review.corrected"]  # the stub gives the key: the name is the "none" label
    assert shown["both"] == ["ui.review.corrected"]  # one toast of answers at a time
    assert shown["left"] == 2 and "ui.label.undo" in shown["undo"]


@needs_node
def test_apply_set_draws_the_classes_with_the_source_given():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
mod.applySet(s, s.queue.items[1], ["c1", "c2"], "confirmed");
return { label: s.queue.items[1].label, counts: s.summary.per_class, labeled: s.summary.labeled, writes: writes() };
""",
    )

    assert shown["label"] == {"class_id": "c1", "classes": ["c1", "c2"], "source": "confirmed", "rev": 0}
    assert shown["counts"] == {"c1": 1, "c2": 1} and shown["labeled"] == 1
    assert shown["writes"] == []  # it only draws: the caller writes


@needs_node
def test_a_class_key_on_a_suggested_image_changes_the_suggested_set():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
s.queue.at = 1;
s.openSuggestion = { image_id: "i2", class_id: "c2", level: "likely", classes: [{ class_id: "c2", score: 0.9 }] };
mod.toggleClass(s, classes[0], "key");
await tick();
s.queue.at = 0;
mod.toggleClass(s, classes[0], "key");  // the suggestion is of another image: it starts empty
await tick();
return writes();
""",
    )

    assert shown == [["i2", ["c2", "c1"], "key"], ["i1", ["c1"], "key"]]


@needs_node
def test_a_refused_set_goes_back_and_a_set_read_from_elsewhere_is_shown():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
s.outcome = { status: "error", error: new Error("down") };
mod.toggleClass(s, classes[0], "key");
await tick();
await tick();
const back = s.queue.items[0].label;
const changed = mod.takeSet(s, s.queue.items[0], { classes: ["c2"], complete: true, source: "human", rev: 5 });
const same = mod.takeSet(s, s.queue.items[0], { classes: ["c2"], complete: true, source: "human", rev: 5 });
return { back, retry: typeof s.retryLast, changed, same, label: s.queue.items[0].label };
""",
    )

    assert shown["back"] is None and shown["retry"] == "function"
    assert shown["changed"] is True and shown["same"] is False
    assert shown["label"] == {"class_id": "c2", "classes": ["c2"], "source": "human", "rev": 5}
