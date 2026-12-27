from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "label", "label-review.js")

SCREEN = """
globalThis.CSS = { escape: (v) => String(v) };
const toasts = document.createElement("div");
toasts.setAttribute("id", "toasts");
document.body.append(toasts);
const toastTexts = () => toasts.querySelectorAll(".toast-message").map((n) => n.textContent.trim());
const calls = [];
const log = (name) => (...args) => { calls.push([name, ...args]); };
const requests = [];
let routes = {};
globalThis.fetch = async (url) => {
  requests.push(url);
  const hit = Object.keys(routes).find((key) => url.includes(key));
  if (!hit) {
    return { ok: false, status: 500, json: async () => ({ error: { code: "boom", message: "no" } }),
  headers: new Headers() };
  }
  return { ok: true, status: 200, json: async () => routes[hit], headers: new Headers() };
};
const root = document.createElement("div");
for (const id of ["label-current", "label-queue-count", "label-queue-title"]) {
  const node = document.createElement("div");
  node.setAttribute("id", id);
  root.append(node);
}
for (const id of ["label-clear", "label-undo", "label-redo"]) {
  const node = document.createElement("button");
  node.setAttribute("id", id);
  root.append(node);
}
const s = {
  root,
  base: "/api/projects/p1",
  project: { id: "p1", type: "detection" },
  scope: null,
  signal: liveSignal(),
  classIds: [],
  byId: new Map(),
  filter: { kind: "to_label" },
  loadedModel: null,
  hasModel: false,
  review: null,
  summary: null,
  progress: { update: log("progress.update") },
  goal: { refresh: log("goal.refresh") },
  picker: { setCounts: log("picker.setCounts") },
  learn: { refresh: log("learn.refresh") },
  legend: { element: document.createElement("div") },
  reviewFilter: {
    setCounts: log("reviewFilter.setCounts"),
    setModel: log("reviewFilter.setModel"),
    setNewer: log("reviewFilter.setNewer"),
    set: log("reviewFilter.set"),
    state: () => ({ segment: "review" }),
    openCount: () => 2,
  },
  queue: { current: () => null, state: () => ({ total: 0 }), reload: log("queue.reload") },
  session: { canUndo: () => false, canRedo: () => false },
  outline: { hide: log("outline.hide"), show: log("outline.show") },
  info: { update: log("info.update") },
};
"""


@needs_node
def test_shift_review_moves_the_counts_at_once_for_an_answer_and_for_its_undo():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
s.review = { to_review: 5, to_label: 2, labeled: 7, likely: 3, uncertain: 2 };
mod.shiftReview(s, "likely", "labeled", -1);
const answered = { ...s.review };
mod.shiftReview(s, "likely", "labeled", 1);
return { answered, undone: s.review, calls: calls.filter((c) => c[0] === "reviewFilter.setCounts").length };
""",
    )

    assert shown["answered"] == {"to_review": 4, "to_label": 2, "labeled": 8, "likely": 2, "uncertain": 2}
    assert shown["undone"] == {"to_review": 5, "to_label": 2, "labeled": 7, "likely": 3, "uncertain": 2}
    assert shown["calls"] == 2


@needs_node
def test_shift_review_never_goes_below_zero_and_ignores_a_screen_without_counts():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
mod.shiftReview(s, "likely", "to_label", -1);
const nothing = { review: s.review, calls: calls.length };
s.review = { to_review: 0, to_label: 0, labeled: 0, likely: 0 };
mod.shiftReview(s, "likely", "to_label", 1);
return { nothing, review: s.review };
""",
    )

    assert shown["nothing"] == {"review": None, "calls": 0}
    assert shown["review"] == {"to_review": 1, "to_label": 0, "labeled": 0, "likely": 1}


@needs_node
def test_the_first_version_fills_the_list_without_a_newer_line():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
s.review = { model: 3, to_review: 1, labeled: 0 };
mod.checkVersion(s);
return { loaded: s.loadedModel, hasModel: s.hasModel, legend: s.legend.element.hidden,
  calls: calls.map((c) => c[0]) };
""",
    )

    assert shown["loaded"] == 3 and shown["hasModel"] is True
    assert shown["legend"] is False
    assert shown["calls"] == ["reviewFilter.setModel", "reviewFilter.setCounts"]


@needs_node
def test_the_first_version_reloads_an_empty_review_list_in_place():
    calls = dom_run(
        MODULE,
        SCREEN
        + """
s.review = { model: 1, to_review: 1, labeled: 0 };
s.filter = { kind: "review" };
mod.checkVersion(s);
return calls.filter((c) => c[0] === "queue.reload");
""",
    )

    assert calls == [["queue.reload", {"kind": "review"}]]


@needs_node
def test_a_newer_version_only_adds_a_line_and_the_same_version_removes_it():
    calls = dom_run(
        MODULE,
        SCREEN
        + """
s.loadedModel = 2;
s.review = { model: 4, to_review: 3, to_label: 0 };
mod.checkVersion(s);
s.review = { model: 2, to_review: 3, to_label: 0 };
mod.checkVersion(s);
s.review = { model: null };
mod.checkVersion(s);
return { calls, loaded: s.loadedModel };
""",
    )

    assert calls["calls"] == [["reviewFilter.setNewer", 4], ["reviewFilter.setNewer", None]]
    assert calls["loaded"] == 2


@needs_node
def test_a_newer_version_is_taken_at_once_when_no_image_is_left_to_suggest_for():
    calls = dom_run(
        MODULE,
        SCREEN
        + """
s.loadedModel = 2;
s.review = { model: 3, to_review: 0, to_label: 0 };
mod.checkVersion(s);
const shown = calls.map((c) => (c[0] === "reviewFilter.setCounts" ? [c[0], c[2]] : c));
return { calls: shown, loaded: s.loadedModel };
""",
    )

    assert calls["calls"] == [["reviewFilter.setCounts", 3], ["reviewFilter.setNewer", None]]
    assert calls["loaded"] == 3


@needs_node
def test_refresh_summary_reads_the_project_numbers_and_redraws_the_screen():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
routes = {
  "labels/summary": {
    total_images: 10, labeled: 4, per_class: { c1: 4 }, suggestions: { model: 1, to_review: 2, labeled: 1 },
  },
};
await mod.refreshSummary(s);
return { urls: requests, summary: s.summary, review: s.review, loaded: s.loadedModel,
  calls: calls.map((c) => c[0]), heading: root.querySelector("#label-queue-count").textContent };
""",
    )

    assert [url for url in shown["urls"] if "labels/summary" in url] == ["/api/projects/p1/labels/summary?"]
    assert shown["summary"]["labeled"] == 4 and shown["summary"]["unlabeled"] == 6
    assert shown["review"]["to_review"] == 2 and shown["loaded"] == 1
    assert shown["calls"][:3] == ["goal.refresh", "progress.update", "picker.setCounts"]
    assert "learn.refresh" in shown["calls"]
    assert shown["heading"] == ""  # the open tab has its number: the heading does not repeat it


@needs_node
def test_refresh_summary_keeps_what_is_on_screen_when_the_api_fails():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
s.summary = { labeled: 1 };
await mod.refreshSummary(s);
return { summary: s.summary, calls };
""",
    )

    assert shown == {"summary": {"labeled": 1}, "calls": [["goal.refresh"]]}  # the goal line reads on its own


@needs_node
def test_schedule_summary_waits_and_a_second_call_restarts_the_wait():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
routes = { "labels/summary": { total_images: 2, labeled: 1, per_class: {} } };
const clock = fakeClock();
const asked = () => requests.filter((u) => u.includes("/labels/summary")).length;
mod.scheduleSummary(s);
await clock.advance(300);
mod.scheduleSummary(s);  // the wait starts again from here
await clock.advance(300);
const early = asked();
await clock.advance(200);
return { early, late: asked() };
""",
    )

    assert shown["early"] == 0
    assert shown["late"] == 1


@needs_node
def test_a_refresh_drops_the_read_already_planned():
    # the end of a write plans a read, and Undo reads at once: the planned one would only repeat it
    shown = dom_run(
        MODULE,
        SCREEN
        + """
routes = { "labels/summary": { total_images: 2, labeled: 1, per_class: {} } };
const clock = fakeClock();
mod.scheduleSummary(s);
await mod.refreshSummary(s);
await clock.advance(1000);
return requests.filter((u) => u.includes("/labels/summary")).length;
""",
    )

    assert shown == 1


@needs_node
def test_show_chosen_level_reads_the_version_card_once_and_hides_the_line_without_a_model():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
const shows = [];
s.likelyNote = { show: (...args) => shows.push(args) };
routes = { "/models/7": { likely_choice: "target", likely_level: 0.9 } };
s.loadedModel = 7;
await mod.showChosenLevel(s);
await mod.showChosenLevel(s);
s.loadedModel = null;
await mod.showChosenLevel(s);
return { shows, requests };
""",
    )

    assert shown["shows"] == [[7, "target", 0.9], [None]]
    assert shown["requests"] == ["/api/projects/p1/models/7"]


@needs_node
def test_show_chosen_level_hides_the_line_when_the_card_cannot_be_read():
    shows = dom_run(
        MODULE,
        SCREEN
        + """
const shows = [];
s.likelyNote = { show: (...args) => shows.push(args) };
s.loadedModel = 9;
await mod.showChosenLevel(s);
return shows;
""",
    )

    assert shows == [[None]]


@needs_node
def test_choose_review_sets_the_filter_and_loads_the_list_of_its_segment():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
s.orderKey = "label_order.p1.detection";
s.order = "score";
s.filters = { set: (filter) => calls.push(["filters.set", filter]) };
s.reviewFilter.state = () => ({ segment: "review", level: "likely", includeReference: false,
  order: "score" });
mod.chooseReview(s, { level: "likely" });
return { calls: calls.filter((c) => ["reviewFilter.set", "filters.set", "queue.reload"].includes(c[0])),
  filter: s.filter };
""",
    )

    assert shown["filter"]["kind"] == "review" and shown["filter"]["level"] == "likely"
    assert [call[0] for call in shown["calls"]] == ["reviewFilter.set", "filters.set", "queue.reload"]
    assert shown["calls"][0][1] == {"level": "likely"}


@needs_node
def test_forget_does_nothing_without_an_image_and_says_when_it_could_not_save():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
s.session.cached = () => ({ rejected: [{ class_id: "c1" }, { class_id: "c1", forgotten_at: "x" }] });
s.session.forget = async (id, classId) => { calls.push(["forget", id,
  classId]); return { status: s.status }; };
await mod.forget(s, "c1");
const none = calls.length;
s.queue.current = () => ({ id: "i1", name: "a.jpg", width: 4, height: 3 });
s.queue.index = () => 0;
s.status = "failed";
await mod.forget(s, "c1");
return { none, calls: calls.filter((c) => c[0] === "forget"), toasts: toastTexts() };
""",
    )

    assert shown["none"] == 0
    assert shown["calls"] == [["forget", "i1", "c1"]]
    assert shown["toasts"] == ["ui.review.not_saved"]


@needs_node
def test_open_batch_counts_the_whole_scope_and_opens_the_dialog_of_whole_images_once():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
s.review = { likely: 0 };
await mod.openBatch(s);
const none = requests.length;
s.review = { likely: 4 };
routes = { "/suggestions/summary": { boxes: { likely: 3 }, images: { likely: 3 } } };
await mod.openBatch(s);
await mod.openBatch(s);
const dialog = document.body.querySelector("dialog");
return { none, asked: requests.filter((url) => url.includes("/suggestions/summary")).length,
  title: dialog.querySelector(".dialog-title").textContent,
  intro: dialog.querySelector(".batch-form p").textContent };
""",
    )
    assert shown == {
        "none": 0,
        "asked": 1,
        "title": "ui.boxbatch.class.title",
        "intro": "ui.boxbatch.class.intro",
    }


@needs_node
def test_waiting_suggestions_open_the_review_only_from_an_empty_list_to_label():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
s.filters = { set: log("filters.set") };
s.order = "default";
s.includeHeld = false;
s.reviewFilter.state = () => ({ segment: "review", level: null, includeReference: false, order: "default" });
const run = (kind, total, toReview) => {
  calls.length = 0;
  s.filter = { kind };
  s.queue.state = () => ({ total });
  s.review = { to_review: toReview };
  return [mod.showWaitingSuggestions(s), calls.filter((c) => c[0] === "queue.reload").map((c) => c[1].kind)];
};
return [run("to_label", 0, 26), run("to_label", 3, 26), run("to_label", 0, 0), run("labeled", 0, 5)];
""",
    )
    assert shown[0] == [True, ["review"]]
    assert shown[1:] == [[False, []], [False, []], [False, []]]
