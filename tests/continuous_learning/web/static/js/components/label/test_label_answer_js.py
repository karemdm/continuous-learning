from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "label", "label-answer.js")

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
for (const id of ["label-clear", "label-undo", "label-redo"]) {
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
  project: { id: "p1", type: "detection" },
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
    write: async (...args) => { calls.push(["session.write", ...args]); return s.outcome; },
    undo: async () => { calls.push(["session.undo"]); return s.undone; },
    lastImageId: () => s.lastImageId,
    redo: async () => s.redone,
  },
  outline: { show: log("outline.show"), hide: log("outline.hide") },
  info: { update: log("info.update") },
  reviewFilter: { setNewer: log("reviewFilter.setNewer") },
  legend: { element: document.createElement("div") },
  outcome: { status: "ok", label: { classId: "c1", source: "confirmed", rev: 3 } },
};
const suggest = (extra = {}) => ({ image_id: "i1", class_id: "c1", level: "likely", run: "run1", ...extra });
"""


@needs_node
def test_a_suggestion_can_be_accepted_only_when_it_names_a_known_class_on_an_unlabeled_image():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
const out = {};
out.none = [mod.hasSuggestion(s), mod.canAccept(s)];
s.openSuggestion = suggest();
out.likely = [mod.hasSuggestion(s), mod.canAccept(s)];
s.openSuggestion = suggest({ level: "dont_know" });
out.dontKnow = [mod.hasSuggestion(s), mod.canAccept(s)];
s.openSuggestion = suggest({ class_id: "gone" });
out.gone = [mod.hasSuggestion(s), mod.canAccept(s)];
s.openSuggestion = suggest({ image_id: "i2" });
out.other = [mod.hasSuggestion(s), mod.canAccept(s)];
s.openSuggestion = suggest();
s.queue.items[0].label = { class_id: "c2" };
out.labeled = [mod.hasSuggestion(s), mod.canAccept(s)];
return out;
""",
    )

    assert shown == {
        "none": [False, False],
        "likely": [True, True],
        "dontKnow": [True, False],
        "gone": [True, False],
        "other": [False, False],
        "labeled": [False, False],
    }


@needs_node
def test_accept_labels_the_image_with_the_suggested_class_and_says_it_with_undo():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
s.openSuggestion = suggest();
mod.accept(s);
await tick();
await tick();
const answer = calls.find((c) => c[0] === "session.answer");
return { answer, label: s.queue.items[0].label, summary: s.summary, open: s.openSuggestion,
  forgot: calls.filter((c) => c[0] === "suggestions.forget"), toasts: toastTexts(),
  action: toasts.querySelector("button")?.textContent ?? null };
""",
    )

    assert shown["answer"] == ["session.answer", "i1", "accept", "c1", "run1"]
    assert shown["label"] == {"class_id": "c1", "source": "confirmed", "rev": 3}
    assert shown["summary"]["labeled"] == 1 and shown["summary"]["per_class"] == {"c1": 1}
    assert shown["open"] is None
    assert shown["forgot"] == [["suggestions.forget", "i1"]]
    assert shown["toasts"] == ["ui.review.accepted"]
    assert shown["action"] == "ui.label.undo"


@needs_node
def test_the_undo_of_an_answer_message_takes_back_only_that_answer_and_any_undo_closes_it():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
s.undone = null;
s.openSuggestion = suggest();
mod.accept(s);
await tick();
await tick();
s.lastImageId = "i2";  // another change came after the answer
toasts.querySelector("button").click();
await tick();
const stale = calls.filter((c) => c[0] === "session.undo").length;
s.queue.items[0].label = null;
s.openSuggestion = suggest();
mod.accept(s);
await tick();
await tick();
s.lastImageId = "i1";
toasts.querySelector("button").click();
await tick();
const own = calls.filter((c) => c[0] === "session.undo").length;
s.queue.items[0].label = null;
s.openSuggestion = suggest();
mod.accept(s);
await tick();
await tick();
const before = toastTexts();
await mod.undo(s);
return { stale, own, before, after: toastTexts() };
""",
    )

    assert shown["stale"] == 0 and shown["own"] == 1
    assert "ui.review.accepted" in shown["before"] and "ui.review.accepted" not in shown["after"]


@needs_node
def test_accept_with_several_classes_per_image_answers_the_suggestion_with_every_class():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
s.multi = true;
s.project = { id: "p1", type: "classification", multi_label: true };
const set = [{ class_id: "c1", score: 0.9 }, { class_id: "c2", score: 0.8 },
  { class_id: "gone", score: 0.7 }];
s.openSuggestion = suggest({ classes: set });
s.outcome = { status: "ok", label: { classId: "c1", classes: ["c1", "c2"], source: "confirmed", rev: 3 } };
mod.accept(s);
const drawn = { ...s.queue.items[0].label };
await tick();
await tick();
const after = { answer: calls.find((c) => c[0] === "session.answer"), label: s.queue.items[0].label,
  counts: s.summary.per_class, toasts: toastTexts(),
  writeSets: calls.filter((c) => c[0] === "session.writeSet").length };
return { drawn, after };
""",
    )

    assert shown["after"]["answer"] == ["session.answer", "i1", "accept", "c1", "run1"]  # the review route
    assert shown["after"]["writeSets"] == 0
    both = {"class_id": "c1", "classes": ["c1", "c2"], "source": "confirmed"}
    assert shown["drawn"] == {**both, "rev": 0}  # drawn at once, before the API answers
    assert shown["after"]["label"] == {**both, "rev": 3}
    assert shown["after"]["counts"] == {"c1": 1, "c2": 1}
    assert shown["after"]["toasts"] == ["ui.review.accepted"]


@needs_node
def test_accepting_a_suggested_none_of_these_labels_the_image_with_no_class():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
s.multi = true;
s.project = { id: "p1", type: "classification", multi_label: true };
s.openSuggestion = suggest({ classes: [] });
s.outcome = { status: "ok", label: { classId: null, classes: [], complete: true, source: null, rev: 3 } };
mod.accept(s);
await tick();
await tick();
return { label: s.queue.items[0].label, labeled: s.summary.labeled, counts: s.summary.per_class };
""",
    )

    assert shown["label"] == {"class_id": None, "classes": [], "source": "human", "rev": 3}
    assert (shown["labeled"], shown["counts"]) == (1, {})


@needs_node
def test_an_answer_is_sent_before_the_next_image_opens():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
s.autoAdvance = true;
s.openSuggestion = suggest();
mod.accept(s);
await tick();
await tick();
return calls.map((c) => c[0]).filter((name) => name === "session.answer" || name === "queue.move");
""",
    )

    assert shown == ["session.answer", "queue.move"]


@needs_node
def test_reject_sends_the_answer_without_a_class_and_names_the_rejected_one():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
s.openSuggestion = suggest();
s.outcome = { status: "ok", label: { classId: null } };
mod.reject(s);
await tick();
await tick();
return { answer: calls.find((c) => c[0] === "session.answer"), label: s.queue.items[0].label ?? null,
  update: calls.find((c) => c[0] === "queue.update"), toasts: toastTexts() };
""",
    )

    assert shown["answer"] == ["session.answer", "i1", "reject", None, "run1"]
    assert shown["label"] is None
    assert shown["update"] == ["queue.update", "i1", {"suggestion": None}]
    assert shown["toasts"] == ["ui.review.rejected_class"]


@needs_node
def test_one_class_taken_out_of_a_suggested_set_keeps_the_image_and_reads_the_suggestion_again():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
s.multi = true;
s.project = { id: "p1", type: "classification", multi_label: true };
const sets = [{ class_id: "c1", score: 0.9 }, { class_id: "c2", score: 0.8 }];
s.openSuggestion = suggest({ classes: sets });
const after = suggest({ classes: [sets[0]], level: "uncertain", top: [], near: [], has_suggestion: true });
s.suggestions.load = async () => { calls.push(["suggestions.load"]); return after; };
s.outcome = { status: "ok", label: { classId: null, rev: 4 } };
await mod.rejectClass(s, "c2");
return { answer: calls.find((c) => c[0] === "session.answer"),
  loaded: calls.some((c) => c[0] === "suggestions.load"), kept: s.queue.indexOfId("i1"),
  open: s.openSuggestion?.classes ?? null, toasts: toastTexts() };
""",
    )

    assert shown["answer"] == ["session.answer", "i1", "reject", "c2", "run1"]
    assert shown["loaded"] is True and shown["kept"] == 0
    assert shown["open"] == [{"class_id": "c1", "score": 0.9}]
    assert shown["toasts"] == ["ui.review.rejected_one"]


@needs_node
def test_one_class_taken_out_after_another_tab_changed_the_set_shows_that_set():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
s.multi = true;
s.project = { id: "p1", type: "classification", multi_label: true };
s.openSuggestion = suggest({ classes: [{ class_id: "c1", score: 0.9 }, { class_id: "c2", score: 0.8 }] });
s.suggestions.load = async () => null;
s.outcome = { status: "conflict", current: { classId: "c1", classes: ["c1"], source: "human", rev: 7 } };
await mod.rejectClass(s, "c2");
return { label: s.queue.items[0].label, toasts: toastTexts(),
  picker: calls.filter((c) => c[0] === "picker.setCurrent").at(-1) };
""",
    )

    assert shown["label"] == {"class_id": "c1", "source": "human", "rev": 7, "classes": ["c1"]}
    assert shown["picker"] == ["picker.setCurrent", ["c1"]]
    assert shown["toasts"] == ["ui.label.multi.conflict"]


@needs_node
def test_reject_in_an_anomaly_type_with_two_classes_gives_the_other_class_and_send_to_label_keeps_none():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
s.project = { id: "p1", type: "anomaly" };
s.openSuggestion = suggest();
const other = mod.otherSide(s);
s.outcome = { status: "ok", label: { classId: "c2", source: "corrected", rev: 1 } };
mod.reject(s);
await tick();
await tick();
const answered = calls.find((c) => c[0] === "session.answer");
calls.length = 0;
s.queue.at = 1;
s.openSuggestion = suggest({ image_id: "i2" });
s.outcome = { status: "ok", label: { classId: null } };
mod.sendToLabel(s);
await tick();
await tick();
s.byId = new Map([...s.byId, ["c3", { id: "c3", name: "Dent" }]]);  // three classes: no single other side
return {
  other: other?.name, answered, sent: calls.find((c) => c[0] === "session.answer"), three: mod.otherSide(s),
};
""",
    )

    assert shown["other"] == "Rock"
    assert shown["answered"] == ["session.answer", "i1", "correct", "c2", "run1"]
    assert shown["sent"] == ["session.answer", "i2", "reject", None, "run1"]
    assert shown["three"] is None


@needs_node
def test_a_class_over_a_dont_know_in_the_review_says_so_with_undo():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
s.filter = { kind: "review" };
s.summary.review = { total: 1, levels: {} };
s.queue.remove = (id) => ({ index: s.queue.indexOfId(id), wasCurrent: false });
s.outcome = { status: "ok", label: { class_id: "c2", source: "human", rev: 1 } };
s.openSuggestion = suggest({ level: "dont_know" });
s.queue.items[0].suggestion = s.openSuggestion;
mod.assign(s, classes[1], "key");
await tick();
const undo = toasts.querySelectorAll(".toast button").map((b) => b.textContent);
return { toasts: toastTexts(), left: s.answered.has("i1"), undo };
""",
    )

    assert shown["toasts"] == ["ui.review.corrected"] and shown["left"]
    assert "ui.label.undo" in shown["undo"]


@needs_node
def test_accept_and_reject_on_a_dont_know_send_nothing_and_say_how_to_give_a_class():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
s.openSuggestion = suggest({ level: "dont_know" });
mod.accept(s);
mod.reject(s);
await tick();
return { sent: calls.filter((c) => c[0] === "session.answer").length, toasts: toastTexts() };
""",
    )

    assert shown["sent"] == 0
    assert shown["toasts"] and set(shown["toasts"]) == {"ui.review.dont_know_keys"}


@needs_node
def test_accept_while_the_suggestion_to_review_loads_sends_nothing_and_says_to_wait():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
s.loadingSuggestion = "i1";
const toLabel = mod.suggestionLoading(s);  // in To label an image without a suggestion is the usual case
s.filter = { kind: "review" };
const loading = mod.suggestionLoading(s);
mod.accept(s);
await tick();
const sent = calls.filter((c) => c[0] === "session.answer").length;
return { toLabel, loading, sent, toasts: toastTexts() };
""",
    )

    assert shown["toLabel"] is False and shown["loading"] is True
    assert shown["sent"] == 0 and shown["toasts"] == ["ui.review.wait_suggestion"]


@needs_node
def test_a_failed_answer_takes_the_label_back_and_offers_retry():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
s.openSuggestion = suggest();
s.outcome = { status: "failed", error: new Error("down") };
mod.accept(s);
await tick();
await tick();
return { label: s.queue.items[0].label, answered: s.answered.size, toasts: toastTexts(),
  retry: toasts.querySelector("button")?.textContent ?? null };
""",
    )

    assert shown["label"] is None
    assert shown["answered"] == 0
    assert shown["toasts"] == ["ui.review.not_saved"]
    assert shown["retry"] == "ui.retry"


@needs_node
def test_an_answer_another_tab_made_first_keeps_its_label_and_says_so():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
s.openSuggestion = suggest();
const theirs = { classId: "c2", classes: ["c2"], complete: false, source: "human", rev: 5 };
s.outcome = { status: "conflict", current: theirs };
mod.accept(s);
await tick();
await tick();
const labeled = { label: s.queue.items[0].label, toasts: toastTexts(),
  picker: calls.filter((c) => c[0] === "picker.setCurrent").at(-1) };
toasts.querySelectorAll(".toast").forEach((n) => n.remove());
s.queue.items[0].label = null;
s.queue.items[0].suggestion = { level: "likely" };
s.openSuggestion = suggest();
s.outcome = { status: "conflict", current: { classId: null, classes: [], complete: false, rev: 6 } };
mod.accept(s);
await tick();
await tick();
return { labeled, open: { label: s.queue.items[0].label, suggestion: s.queue.items[0].suggestion,
  toasts: toastTexts() } };
""",
    )

    assert shown["labeled"]["label"] == {"class_id": "c2", "source": "human", "rev": 5}
    assert shown["labeled"]["picker"] == ["picker.setCurrent", "c2"]
    assert shown["labeled"]["toasts"] == ["ui.label.answer.conflict"]
    assert shown["open"]["label"] is None and shown["open"]["suggestion"] == {"level": "likely"}
    assert shown["open"]["toasts"] == ["ui.label.answer.conflict_open"]


@needs_node
def test_assign_labels_the_image_remembers_the_recent_class_and_ignores_the_same_class():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
s.outcome = { status: "ok", label: { rev: 2, source: "human" }, before: null };
mod.assign(s, classes[1], "key");
await tick();
await tick();
const first = { write: calls.find((c) => c[0] === "session.write"), label: s.queue.items[0].label,
  recent: s.recent, summary: s.summary.per_class };
calls.length = 0;
mod.assign(s, classes[1], "click");
await tick();
return { first, again: calls.filter((c) => c[0] === "session.write").length };
""",
    )

    assert shown["first"]["write"] == ["session.write", "i1", "c2", "human", "key"]
    assert shown["first"]["label"]["class_id"] == "c2"
    assert shown["first"]["recent"] == ["c2"]
    assert shown["first"]["summary"] == {"c2": 1}
    assert shown["again"] == 0


@needs_node
def test_a_label_for_an_image_removed_elsewhere_leaves_the_list_with_the_whole_message():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
const note = document.createElement("p");
note.setAttribute("id", "label-save");
root.append(note);
queue.remove = (id) => { const index = queue.indexOfId(id); queue.items.splice(index, 1); return { index,
  wasCurrent: false }; };
const error = Object.assign(new Error("gone"), { code: "image_not_found" });
s.outcome = { status: "error", error };
mod.assign(s, classes[0], "key");
await tick();
await tick();
return { items: queue.items.map((item) => item.id), retry: s.retryLast ?? null, hidden: note.hidden,
  toasts: toasts.querySelectorAll(".toast-message").length };
""",
    )

    assert shown["items"] == ["i2"]
    assert shown["retry"] is None
    assert shown["hidden"] is True
    assert shown["toasts"] == 1


@needs_node
def test_assign_over_a_class_someone_else_gave_says_what_was_replaced():
    toasts = dom_run(
        MODULE,
        SCREEN
        + """
s.queue.items[0].label = { class_id: "c1", source: "human", rev: 1 };
s.outcome = { status: "ok", label: { rev: 2, source: "human" }, before: "c1" };
mod.assign(s, classes[1]);
await tick();
await tick();
return toastTexts();
""",
    )

    assert toasts == ["ui.label.changed"]


@needs_node
def test_assign_does_nothing_without_an_image_on_screen():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
s.queue.items = [];
mod.assign(s, classes[0]);
return { calls, recent: s.recent ?? null };
""",
    )

    assert shown == {"calls": [], "recent": None}


@needs_node
def test_clear_label_takes_the_class_off_and_does_nothing_for_an_unlabeled_image():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
s.outcome = { status: "ok", label: { rev: 2 }, before: "c2" };
mod.clearLabel(s);
const none = calls.length;
s.queue.items[0].label = { class_id: "c2", source: "human", rev: 1 };
s.summary = { total_images: 2, labeled: 1, unlabeled: 1, per_class: { c2: 1 } };
mod.clearLabel(s);
await tick();
return { none, write: calls.find((c) => c[0] === "session.write"), label: s.queue.items[0].label,
  summary: s.summary };
""",
    )

    assert shown["none"] == 0
    assert shown["write"] == ["session.write", "i1", None, "human", None]
    assert shown["label"] is None
    assert shown["summary"]["labeled"] == 0 and shown["summary"]["per_class"] == {"c2": 0}


@needs_node
def test_take_label_ignores_the_same_label_and_warns_when_a_class_was_replaced():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
const image = s.queue.items[0];
image.label = { class_id: "c1", source: "human", rev: 1 };
const same = mod.takeLabel(s, image, { classId: "c1", source: "human", rev: 1 });
const quiet = toastTexts().length;
const changed = mod.takeLabel(s, image, { classId: "c2", source: "human", rev: 2 });
const cleared = mod.takeLabel(s, image, { classId: null, source: null, rev: 3 });
return { same, quiet, changed, cleared, label: image.label, toasts: toastTexts() };
""",
    )

    assert shown["same"] is False and shown["quiet"] == 0
    assert shown["changed"] is True and shown["cleared"] is True
    assert shown["label"] is None
    assert shown["toasts"] == ["ui.label.changed_elsewhere"]


@needs_node
def test_undo_with_nothing_to_take_back_says_so():
    toasts = dom_run(
        MODULE,
        SCREEN
        + """
s.undone = null;
await mod.undo(s);
return toastTexts();
""",
    )

    assert toasts == ["ui.label.undo.nothing"]


@needs_node
def test_undo_of_a_label_puts_the_previous_class_back_and_says_it_is_done():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
s.queue.items[0].label = { class_id: "c1", source: "human", rev: 2 };
s.undone = { status: "ok", imageId: "i1", classId: "c2", label: { rev: 3, source: "human" } };
await mod.undo(s);
return { label: s.queue.items[0].label, toasts: toastTexts() };
""",
    )

    assert shown["label"] == {"class_id": "c2", "source": "human", "rev": 3}
    assert shown["toasts"] == ["ui.label.undo.done"]


@needs_node
def test_create_class_gives_the_new_class_to_the_image():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
s.outcome = { status: "ok", label: { rev: 2, source: "human" }, before: null };
await mod.createClass(s, "Ice");
await tick();
return { write: calls.find((c) => c[0] === "session.write") };
""",
    )

    assert shown["write"] == ["session.write", "i1", "c9", "human", "key"]
