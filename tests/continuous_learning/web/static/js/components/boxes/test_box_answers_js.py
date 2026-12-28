from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "boxes", "box-answers.js")

SCREEN = """
const toasts = document.createElement("div");
toasts.id = "toasts";
document.body.append(toasts);
const toastTexts = () => toasts.querySelectorAll(".toast-message").map((n) => n.textContent.trim());
const calls = [];
const root = document.createElement("div");
const liveNode = document.createElement("p");
liveNode.id = "label-live";
root.append(liveNode);
const flags = { selected: null, active: false, count: 0, total: 0, complete: false, answered: true };
const s = {
  shaped: false,
  q: (selector) => root.querySelector(selector),
  queue: { current: () => ({ id: "img1" }) },
  session: { state: () => ({ complete: flags.complete, rev: 4, rejected: [] }) },
  editor: {
    selected: () => flags.selected,
    selectedIds: () => (flags.selected ? [flags.selected.id] : []),
    select: (id) => { calls.push(["select", id]); flags.selected = id; },
    deleteSelected: () => calls.push(["deleteSelected"]),
  },
  review: {
    select: (id, on) => calls.push(["review.select", id, on]),
    active: () => flags.active,
    reject: () => { calls.push(["reject"]); return flags.answered; },
    accept: () => { calls.push(["accept"]); return flags.answered; },
    rejectOne: (id) => { calls.push(["rejectOne", id]); return flags.answered; },
    count: () => flags.count,
    tally: () => ({ total: flags.total }),
    acceptAll: (every) => { calls.push(["acceptAll", every]); return flags.accepted ?? 2; },
    acceptRegion: () => flags.region ?? false,
  },
};
"""


@needs_node
def test_selecting_a_suggestion_deselects_the_box_while_a_box_row_selects_the_box():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
        mod.selectShape(s, "box1", false);
        flags.selected = { id: "box1" };
        mod.selectShape(s, "sug1", true);
        return calls;
        """,
    )
    assert shown == [["select", "box1"], ["select", None], ["review.select", "sug1", True]]


@needs_node
def test_ctrl_or_shift_on_a_box_row_extends_the_selection_and_a_suggestion_row_never_does():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
        s.editor.toggle = (id) => calls.push(["toggle", id]);
        s.editor.extendTo = (id) => calls.push(["extendTo", id]);
        mod.selectShape(s, "box1", false, "toggle");
        mod.selectShape(s, "box2", false, "range");
        mod.selectShape(s, "sug1", true, "toggle");
        return calls;
        """,
    )
    assert shown == [["toggle", "box1"], ["extendTo", "box2"], ["review.select", "sug1", True]]


@needs_node
def test_delete_removes_the_selected_box_else_rejects_the_active_suggestion():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
        flags.selected = { id: "b" };
        mod.deleteSelection(s);
        flags.selected = null;
        mod.deleteSelection(s);
        flags.active = true;
        flags.count = 1;
        mod.deleteSelection(s);
        return calls;
        """,
    )
    assert shown == [["deleteSelected"], ["reject"]]


@needs_node
def test_the_last_answered_suggestion_says_the_image_is_waiting_to_be_marked_complete():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
        flags.count = 1;
        mod.answerSuggestion(s, false);
        const midway = toastTexts();
        flags.count = 0;
        mod.answerSuggestion(s, false);
        const afterAccept = toastTexts();
        s.shaped = true;
        mod.rejectSuggestion(s, "sug9");
        return { calls, midway, afterAccept, final: toastTexts() };
        """,
    )
    assert shown["calls"] == [["accept"], ["accept"], ["rejectOne", "sug9"]]
    assert shown["midway"] == []
    assert shown["afterAccept"] == ["ui.boxreview.all_answered"]
    assert shown["final"] == ["ui.maskreview.all_answered"]


@needs_node
def test_nothing_is_said_when_the_image_is_complete_or_the_answer_changed_nothing():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
        flags.complete = true;
        mod.answerSuggestion(s, true);
        flags.complete = false;
        flags.answered = false;
        mod.answerSuggestion(s, true);
        return toastTexts();
        """,
    )
    assert shown == []


@needs_node
def test_accept_all_speaks_only_when_nothing_is_left_to_answer():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
        flags.count = 0;
        flags.total = 3;
        mod.acceptAll(s);
        const left = toastTexts();
        flags.total = 0;
        mod.acceptAll(s);
        flags.accepted = 0;
        toasts.replaceChildren();
        mod.acceptAll(s);
        return { calls, left, none: toastTexts() };
        """,
    )
    assert shown["calls"] == [["acceptAll", True]] * 3  # every box the slider shows
    assert shown["left"] == []
    assert shown["none"] == []


@needs_node
def test_a_suggested_region_is_announced_and_a_missing_one_changes_nothing():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
        const tools = [];
        s.editor.setTool = (tool) => tools.push(tool);
        s.editor.brush = { active: () => false };
        s.rail = { element: document.createElement("div"), setPressed() {} };
        s.canvas = { element: document.createElement("div") };
        s.project = { type: "segmentation" };
        mod.useRegionSuggestion(s);
        const before = { tools: tools.slice(), live: liveNode.textContent };
        flags.region = true;
        mod.useRegionSuggestion(s);
        return { before, tools, live: liveNode.textContent };
        """,
    )
    assert shown["before"] == {"tools": [], "live": ""}
    assert shown["tools"] == ["brush"]
    assert shown["live"] == "ui.sam.region.done"


@needs_node
def test_forgetting_rejected_boxes_posts_to_the_image_and_offers_retry_when_it_fails():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
        const urls = [];
        globalThis.fetch = async (url, init) => {
          urls.push([init?.method, url, init?.body]);
          return { ok: false, status: 500, headers: new Headers(),
                   json: async () => ({ detail: "boom", code: "server_error", params: {} }) };
        };
        s.signal = liveSignal();
        s.project = { id: "p1", type: "detection" };
        s.session.flush = async () => {};
        await mod.forgetRejected(s, "c1");
        return { urls, toasts: toastTexts(), buttons: toasts.querySelectorAll("button").length };
        """,
    )
    assert shown["urls"] == [
        ["POST", "/api/projects/p1/types/detection/suggestions/img1/forget", '{"rev":4,"class_id":"c1"}']
    ]
    assert any("ui.review.not_saved" in text for text in shown["toasts"])
    assert shown["buttons"] == 2
