import re

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "label", "label-paint.js")

SCREEN = """
const calls = [];
globalThis.location = { hash: "" };
localStorage.setItem("cl.project", "p4");
const root = document.createElement("div");
const add = (id, tag = "div") => {
  const node = document.createElement(tag);
  node.setAttribute("id", id);
  root.append(node);
  return node;
};
for (const id of ["label-save", "label-canvas", "label-zoom", "label-current", "label-note",
  "label-empty-state", "label-empty-state-text", "label-empty", "label-empty-title",
  "label-empty-text"]) add(id);
for (const id of ["label-fit", "label-zoom-in", "label-zoom-out", "label-clear", "label-undo", "label-redo",
  "label-empty-link", "label-empty-state-action"]) add(id, "button");
const classes = [{ id: "c1", name: "Snow", color: "#112233" }, { id: "c2", name: "Rock", color: "#445566" }];
const s = {
  root,
  project: { id: "p4", type: "detection" },
  byId: new Map(classes.map((c) => [c.id, c])),
  summary: { unlabeled: 0 },
  filter: { kind: "to_label" },
  revealed: new Set(),
  includeHeld: false,
  scope: null,
  queue: {
    items: [{ id: "i1", name: "one.jpg", width: 1200, height: 800 }],
    at: 0,
    current() { return this.items[this.at] ?? null; },
    index() { return this.at; },
    state: () => ({ total: 1 }),
    reload: (filter) => calls.push(["queue.reload", filter]),
  },
  session: { canUndo: () => s.canUndo ?? false, canRedo: () => s.canRedo ?? false,
    cached: () => s.cache ?? null },
  outline: { show: (level) => calls.push(["outline.show", level]), hide: () => calls.push(["outline.hide"]) },
  info: { update: (view) => calls.push(["info.update", view]) },
  legend: { element: document.createElement("div") },
};
const byId = (id) => root.querySelector(`#${id}`);
"""


@needs_node
def test_describe_class_says_assign_replace_or_current_and_the_key_of_the_first_nine():
    said = dom_run(
        MODULE,
        SCREEN
        + """
const snow = s.byId.get("c1");
const none = mod.describeClass(s, snow, 3, 0);
s.queue.items[0].label = { class_id: "c2" };
const replace = mod.describeClass(s, snow, 3, 8);
s.queue.items[0].label = { class_id: "c1" };
const current = mod.describeClass(s, snow, 3, 9);
return { none, replace, current };
""",
    )

    assert said["none"].startswith("ui.label.class.assign")
    assert said["none"].endswith("ui.label.class.key")
    assert said["replace"].startswith("ui.label.class.replace")
    assert said["replace"].endswith("ui.label.class.key")
    assert said["current"].startswith("ui.label.class.current")
    assert "ui.label.class.key" not in said["current"]


@needs_node
def test_paint_save_shows_the_state_and_clears_the_retry_after_a_good_write():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
s.retryLast = () => {};
mod.paintSave(s, "saving");
const saving = { state: byId("label-save").dataset.state, text: byId("label-save").textContent,
  retry: s.retryLast };
mod.paintSave(s, "saved");
return { saving, saved: { state: byId("label-save").dataset.state, text: byId("label-save").textContent,
  icon: byId("label-save").querySelector(".save-icon").children.length } };
""",
    )

    assert shown["saving"] == {"state": "saving", "text": "ui.label.save.saving", "retry": None}
    assert shown["saved"]["state"] == "saved"
    assert shown["saved"]["text"] == "ui.label.save.saved"
    assert shown["saved"]["icon"] == 1


@needs_node
def test_paint_save_offers_retry_after_an_error_that_may_work_again():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
s.retryLast = () => calls.push(["retry"]);
mod.paintSave(s, "error", { status: 0, code: "offline", message: "down" });
const box = byId("label-save");
const button = box.querySelector("button");
button.click();
const marked = byId("label-canvas").dataset.save;
const failed = { state: box.dataset.state,
  text: box.querySelector("span:last-of-type") ? box.textContent : "" };
mod.paintSave(s, "saved");
return { ...failed, label: button.textContent, calls, marked, cleared: byId("label-canvas").dataset.save };
""",
    )

    assert shown["state"] == "error"
    assert "ui.label.save.offline" in shown["text"]
    assert shown["label"] == "ui.retry"
    assert shown["calls"] == [["retry"]]
    assert shown["marked"] == "error"
    assert shown["cleared"] == ""


@needs_node
def test_paint_zoom_writes_the_zoom_and_disables_the_buttons_that_do_nothing():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
mod.paintZoom(s, 2.5, true);
const zoomed = { text: byId("label-zoom").textContent, fit: byId("label-fit").disabled,
  out: byId("label-zoom-out").disabled, in: byId("label-zoom-in").disabled };
mod.paintZoom(s, 1, true);
const fitted = { fit: byId("label-fit").disabled, out: byId("label-zoom-out").disabled,
  in: byId("label-zoom-in").disabled };
mod.paintZoom(s, 1, false);
return { zoomed, fitted, empty: byId("label-zoom-in").disabled };
""",
    )

    assert re.fullmatch("2[.,]5×", shown["zoomed"]["text"])
    assert shown["zoomed"] == {"text": shown["zoomed"]["text"], "fit": False, "out": False, "in": False}
    assert shown["fitted"] == {"fit": True, "out": True, "in": False}
    assert shown["empty"] is True


@needs_node
def test_an_image_kept_to_measure_hides_its_suggestion_until_it_is_revealed():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
const held = { id: "h", reference: { seen: false } };
const seen = { id: "s", reference: { seen: true } };
const plain = { id: "p" };
const before = [mod.isHeld(s, held), mod.isHeld(s, seen), mod.isHeld(s, plain), mod.isHeld(s, null)];
const hidden = mod.hiddenHeld(s, held);
s.revealed.add("h");
return { before, hidden, after: mod.hiddenHeld(s, held), plain: mod.hiddenHeld(s, plain) };
""",
    )

    assert shown == {"before": [True, False, False, False], "hidden": True, "after": False, "plain": False}


@needs_node
def test_show_note_fills_and_hides_the_note_with_an_optional_button():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
s.endNote = true;
mod.showNote(s, "All done", { label: "Reload", onClick: () => calls.push(["clicked"]) });
const note = byId("label-note");
const open = { hidden: note.hidden, text: note.querySelector("span").textContent,
  button: note.querySelector("button").textContent, endNote: s.endNote };
note.querySelector("button").click();
mod.showNote(s, null);
return { open, calls, hidden: note.hidden, children: note.children.length };
""",
    )

    assert shown["open"] == {"hidden": False, "text": "All done", "button": "Reload", "endNote": False}
    assert shown["calls"] == [["clicked"]]
    assert shown["hidden"] is True and shown["children"] == 0


@needs_node
def test_show_empty_state_shows_a_sentence_and_button_or_hides_itself():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
mod.showEmptyState(s, "Nothing here", { label: "Show all", onClick: () => calls.push(["go"]) });
const box = byId("label-empty-state");
const open = { hidden: box.hidden, text: byId("label-empty-state-text").textContent,
  button: byId("label-empty-state-action").textContent };
byId("label-empty-state-action").onclick();
mod.showEmptyState(s, null);
return { open, calls, hidden: box.hidden };
""",
    )

    assert shown["open"] == {"hidden": False, "text": "Nothing here", "button": "Show all"}
    assert shown["calls"] == [["go"]]
    assert shown["hidden"] is True


@needs_node
def test_show_end_offers_what_comes_next_for_the_images_still_unlabeled_or_the_last_job():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
const note = byId("label-note");
s.summary = { unlabeled: 5 };
s.filter = { kind: "unlabeled" };
mod.showEnd(s);
const more = { text: note.querySelector("span").textContent,
  button: note.querySelector("button").textContent, endNote: s.endNote };
note.querySelector("button").click();
s.summary = { unlabeled: 0 };
s.scope = { task: 1, job: 2 };
s.scopeInfo = { jobs: [1, 2, 3] };
mod.showEnd(s);
const job = { text: note.querySelector("span").textContent,
  button: note.querySelector("button").textContent };
note.querySelector("button").click();
return { more, job, calls, hash: location.hash };
""",
    )

    assert shown["more"] == {
        "text": "ui.label.end.more",
        "button": "ui.label.end.reload",
        "endNote": True,
    }
    assert shown["job"] == {"text": "ui.label.end.job_done", "button": "ui.label.end.next_job"}
    assert shown["calls"] == [["queue.reload", {"kind": "unlabeled"}]]
    assert shown["hash"] == "#/p/p4/label/1/3"


@needs_node
def test_show_end_after_a_learning_offers_the_suggestions_on_their_own_segment():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
const note = byId("label-note");
const chosen = [];
const reviewState = () => ({ segment: chosen.at(-1).segment, level: null, includeReference: false,
  order: s.order });
s.reviewFilter = { set: (next) => chosen.push(next), state: reviewState };
s.filters = { set() {} };
s.classIds = [];
s.summary = { unlabeled: 30 };
s.filter = { kind: "to_label" };
s.review = { to_label: 0, to_review: 30 };
mod.showEnd(s);
const review = [note.querySelector("span").textContent, note.querySelector("button").textContent];
note.querySelector("button").click();
s.review = { to_label: 4, to_review: 26 };
s.filter = { kind: "review" };
mod.showEnd(s);
const label = [note.querySelector("span").textContent, note.querySelector("button").textContent];
note.querySelector("button").click();
const reloads = calls.filter((call) => call[0] === "queue.reload").map((call) => call[1].kind);
return { review, label, chosen: chosen.map((next) => next.segment), filters: reloads };
""",
    )
    assert shown["review"] == ["ui.label.end.review", "ui.label.end.show_review"]
    assert shown["label"] == ["ui.label.end.more", "ui.label.end.show_unlabeled"]
    # each button opens the segment that holds the images, so the tab, the counter and the keys agree
    assert shown["chosen"] == ["review", "to_label"] and shown["filters"] == ["review", "to_label"]


@needs_node
def test_paint_legend_shows_only_when_there_is_something_to_explain():
    hidden = dom_run(
        MODULE,
        SCREEN
        + """
const states = [];
for (const review of [null, { to_review: 0, labeled: 0 }, { to_review: 2 }, { labeled: 1 }]) {
  s.review = review;
  mod.paintLegend(s);
  states.push(s.legend.element.hidden);
}
return states;
""",
    )

    assert hidden == [True, True, False, False]


@needs_node
def test_paint_current_for_a_labeled_image_shows_the_class_and_enables_clear():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
s.queue.items[0].label = { class_id: "c2", source: "human" };
s.canUndo = true;
mod.paintCurrent(s);
const holder = byId("label-current");
const view = calls.find((c) => c[0] === "info.update")[1];
return { labeled: holder.classList.contains("is-labeled"), color: holder.style["--c"],
  clear: byId("label-clear").disabled, undo: byId("label-undo").disabled, redo: byId("label-redo").disabled,
  state: holder.querySelector(".current-state").textContent,
  how: holder.querySelector(".current-how").textContent,
  view: { name: view.name, item: view.item.name, source: view.source, hasReference: view.hasReference },
  outline: calls.filter((c) => c[0].startsWith("outline")) };
""",
    )

    assert shown["labeled"] is True
    assert shown["color"] == "#445566"
    assert shown["clear"] is False and shown["undo"] is False and shown["redo"] is True
    assert shown["state"] == "ui.label.current.is"
    assert shown["how"] == "ui.label.source.human"
    assert shown["view"] == {"name": "one.jpg", "item": "Rock", "source": "human", "hasReference": False}
    assert shown["outline"] == [["outline.hide"]]


@needs_node
def test_paint_current_says_an_imported_label_was_imported():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
s.queue.items[0].label = { class_id: "c2", source: "human" };
s.session.cached = () => ({ source: "human", via: "import" });
mod.paintCurrent(s);
return byId("label-current").querySelector(".current-how").textContent;
""",
    )

    assert shown == "ui.label.source.imported"


@needs_node
def test_paint_current_says_an_image_is_unlabeled_once_its_suggestion_is_read_and_clears_with_no_image():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
mod.paintCurrent(s);
const holder = byId("label-current");
const none = { text: holder.textContent, clear: byId("label-clear").disabled,
  labeled: holder.classList.contains("is-labeled") };
s.project = { ...s.project, type: "anomaly" };
mod.paintCurrent(s);
const anomaly = holder.textContent;
s.project = { ...s.project, type: "classification" };
s.multi = true;
mod.paintCurrent(s);
const multi = holder.textContent;
s.loadingSuggestion = s.queue.current().id;
mod.paintCurrent(s);
const loading = holder.textContent;
calls.length = 0;
s.queue.items = [];
mod.paintCurrent(s);
return { none, anomaly, multi, loading, empty: { children: holder.childNodes.length,
  info: calls.find((c) => c[0] === "info.update")[1] } };
""",
    )

    assert shown["none"] == {"text": "ui.label.current.none", "clear": True, "labeled": False}
    assert shown["anomaly"] == "ui.label.current.none_anomaly"  # says what Normal is for
    assert shown["multi"] == "ui.label.current.none_multi"  # one or more classes, or None of these
    assert shown["loading"] == ""  # its suggestion may still come: nothing is claimed meanwhile
    assert shown["empty"] == {"children": 0, "info": None}


@needs_node
def test_an_image_kept_to_measure_says_so_in_the_strip_and_offers_its_suggestion_once_a_version_exists():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
s.queue.items = [{ id: "i9", name: "kept.jpg", width: 10, height: 10, label: null,
  reference: { class_id: null, seen: false } }];
const holder = byId("label-current");
const read = () => [...holder.children].map((child) => child.className);
s.hasModel = false;
mod.paintCurrent(s);
const none = { pieces: read(), text: holder.textContent, why: holder.querySelector(".held-chip").title };
s.hasModel = true;
mod.paintCurrent(s);
return { none, model: read() };
""",
    )

    # one line in the strip that every image has, so the image does not move between images
    assert shown["none"] == {
        "pieces": ["chip chip-warn held-chip", "muted held-text"],
        "text": "ui.label.held_chipui.label.held_note",
        "why": "ui.label.current.held",
    }
    assert shown["model"] == [
        "chip chip-warn held-chip",
        "muted held-text",
        "btn btn-secondary btn-sm held-show",
    ]


@needs_node
def test_a_suggested_set_of_two_classes_offers_to_take_each_one_out():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
s.multi = true;
s.project = { id: "p4", type: "classification", multi_label: true };
const sets = [{ class_id: "c1", score: 0.9 }, { class_id: "c2", score: 0.8 }];
s.openSuggestion = { image_id: "i1", class_id: "c1", level: "likely", top: [], near: [], classes: sets };
mod.paintCurrent(s);
const two = byId("label-current").querySelectorAll(".suggest-drop").map((b) => b.textContent.trim());
s.openSuggestion = { ...s.openSuggestion, classes: [sets[0]] };
mod.paintCurrent(s);
return { two, one: byId("label-current").querySelectorAll(".suggest-drop").length };
""",
    )

    assert shown == {"two": ["ui.review.not_class", "ui.review.not_class"], "one": 0}


@needs_node
def test_a_suggestion_after_a_rejected_none_of_these_says_so_and_info_gets_the_set_and_the_rejection():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
s.multi = true;
s.project = { id: "p4", type: "classification", multi_label: true };
s.cache = { rejected: [{ class_id: "c1", kind: "none", model: 1, at: "2026-12-01T10:00:00Z" }] };
const top = [{ class_id: "c1", score: 0.4 }, { class_id: "c2", score: 0.3 }];
s.openSuggestion = { image_id: "i1", class_id: "c1", level: "uncertain", top, near: [], classes: [top[0]],
  rejected_none: true };
mod.paintCurrent(s);
const facts = calls.filter((call) => call[0] === "info.update").at(-1)[1];
const note = byId("label-current").querySelector(".suggest-note")?.textContent;
s.cache.rejected[0].forgotten_at = "2026-12-02T10:00:00Z";
mod.paintCurrent(s);
const after = byId("label-current").querySelector(".suggest-note");
return { note, set: facts.suggestion.set.map((item) => item.name), second: facts.suggestion.second,
  rejected: facts.rejected.map((row) => [row.item.id, row.item.name, row.model]), after: after === null };
""",
    )

    assert shown == {
        "note": "ui.learn.rejected_none",
        "set": ["Snow"],
        "second": None,
        "rejected": [[None, "ui.label.none_of_these", 1]],
        "after": True,
    }


@needs_node
def test_paint_queue_says_loading_while_the_list_is_read_and_empty_only_once_it_is_read():
    said = dom_run(
        MODULE,
        SCREEN
        + """
for (const id of ["label-position", "label-goto-total", "label-queue-count", "label-queue-title"]) add(id);
for (const id of ["label-prev", "label-next", "label-first", "label-last"]) add(id, "button");
add("label-goto", "input");
s.reviewFilter = { openCount: () => 0, setOrderReady: () => {} };
s.filters = { announce: (total) => calls.push(["announce", total]) };
s.queue.at = -1;
const texts = [];
for (const loading of [true, false]) {
  s.queue.state = () => ({ total: 0, loading, orderReady: null });
  mod.paintQueue(s);
  texts.push(byId("label-position").textContent);
}
return { texts, calls };
""",
    )

    assert said["texts"] == ["ui.loading", "ui.label.queue.empty"]
    assert said["calls"] == [["announce", 0]]  # the count is announced once the list is read
