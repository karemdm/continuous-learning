from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

from continuous_learning.web.pages import STATIC_DIR

MODULE = ("components", "boxes", "box-nav.js")

SCREEN = """
const calls = [];
const log = (name) => (...args) => { calls.push([name, ...args]); };
const toasts = document.createElement("div");
toasts.id = "toasts";
document.body.append(toasts);
const toastTexts = () => toasts.querySelectorAll(".toast-message").map((n) => n.textContent.trim());
const root = document.createElement("div");
const add = (parent, tag, props = {}, ...kids) => {
  const node = document.createElement(tag);
  Object.entries(props).forEach(([k, v]) => node.setAttribute(k, v));
  parent.append(node, ...kids);
  return node;
};
for (const id of ["label-layout", "label-queue-panel", "label-empty-state", "label-empty-state-title",
  "label-empty-state-text", "label-empty-state-action", "label-empty-state-link", "label-live"]) {
  add(root, "div", { id });
}
const s = {
  root,
  q: (selector) => root.querySelector(selector),
  shaped: false,
  project: { id: "p3", type: "detection", typeList: [{ id: "detection" }, { id: "segmentation" }] },
  say: (key, params = {}) => key + (params.value !== undefined ? `:${params.value}` : ""),
  signal: liveSignal(),
  restart: log("restart"),
  queueOpen: false,
  queueKey: "label_queue",
  classIds: [],
  byId: new Map(),
  filter: { kind: "to_label", classIds: [] },
  counts: null,
  summary: null,
  loadedModel: null,
  includeHeld: false,
  fill: 0,
  fillKey: "box_fill_p3",
  editor: { drawing: () => false, setTool: log("editor.setTool"), brush: { active: () => false } },
  rail: {
    element: document.createElement("div"),
    setPressed: log("rail.setPressed"),
    setLabel: log("rail.setLabel"),
  },
  canvas: { element: document.createElement("div") },
  queue: { reveal: log("queue.reveal") },
};
"""


@needs_node
def test_a_polygon_being_drawn_keeps_the_person_on_the_image_with_a_hint():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
        const free = mod.canLeave(s);
        s.shaped = true;
        s.editor.drawing = () => true;
        const kept = mod.canLeave(s);
        return { free, kept, toasts: toastTexts() };
        """,
    )
    assert shown == {"free": True, "kept": False, "toasts": ["ui.shapes.draft_open"]}


@needs_node
def test_the_queue_panel_opens_and_closes_and_the_choice_is_remembered():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
        s.q("#label-queue-panel").hidden = true;
        mod.setQueueOpen(s, true);
        const open = { layout: s.q("#label-layout").dataset.queue, hidden: s.q("#label-queue-panel").hidden,
                       saved: localStorage.getItem("cl.label_queue"), calls: calls.slice(),
                       state: s.queueOpen };
        calls.length = 0;
        mod.setQueueOpen(s, false);
        return { open, closed: { layout: s.q("#label-layout").dataset.queue,
          hidden: s.q("#label-queue-panel").hidden,
                 saved: localStorage.getItem("cl.label_queue"), calls } };
        """,
    )
    assert shown["open"] == {
        "layout": "open",
        "hidden": False,
        "saved": "open",
        "calls": [
            ["rail.setPressed", "queue", True],
            ["rail.setLabel", "queue", "ui.label.queue.hide"],
            ["queue.reveal"],
        ],
        "state": True,
    }
    assert shown["closed"] == {
        "layout": "closed",
        "hidden": True,
        "saved": "closed",
        "calls": [["rail.setPressed", "queue", False], ["rail.setLabel", "queue", "ui.label.queue.show"]],
    }


@needs_node
def test_a_tool_is_chosen_in_the_editor_and_marked_on_the_rail_and_the_canvas():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
        mod.setTool(s, "box");
        return { calls, tool: s.canvas.element.dataset.tool };
        """,
    )
    assert shown["tool"] == "box"
    assert shown["calls"] == [
        ["editor.setTool", "box"],
        ["rail.setPressed", "select", False],
        ["rail.setPressed", "box", True],
        ["rail.setPressed", "pan", False],
    ]


@needs_node
def test_the_brush_on_a_phone_says_once_that_a_bigger_screen_is_easier():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
        globalThis.matchMedia = (query) => ({ matches: query.includes("767"), media: query });
        s.shaped = true;
        s.project.type = "segmentation";
        s.editor.brush = { active: () => true };
        mod.setTool(s, "brush");
        const first = toastTexts();
        toasts.replaceChildren();
        mod.setTool(s, "brush");
        return { first, again: toastTexts(), hinted: s.brushHinted };
        """,
    )
    assert shown == {"first": ["ui.brush.phone_hint"], "again": [], "hinted": True}


@needs_node
def test_choosing_a_class_makes_it_current_and_gives_it_to_the_selected_box():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
        s.picker = { setCurrent: log("picker.setCurrent") };
        s.draw = { closeSheet: log("draw.closeSheet") };
        s.editor.setClassOfSelected = (id) => { calls.push(["editor.setClassOfSelected", id]); return true; };
        mod.chooseClass(s, { id: "c2" });
        return { currentId: s.currentId, calls };
        """,
    )
    assert shown["currentId"] == "c2"
    assert shown["calls"] == [
        ["picker.setCurrent", "c2"],
        ["draw.closeSheet"],
        ["editor.setClassOfSelected", "c2"],
    ]


@needs_node
def test_the_next_type_is_remembered_for_the_project_and_the_screen_restarts():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
        mod.nextType(s);
        const first = localStorage.getItem("cl.type_p3");
        s.project.type = "segmentation";
        mod.nextType(s);
        const second = localStorage.getItem("cl.type_p3");
        s.project.typeList = [{ id: "detection" }];
        localStorage.removeItem("cl.type_p3");
        mod.nextType(s);
        return { calls, first, second, single: localStorage.getItem("cl.type_p3") };
        """,
    )
    assert shown["calls"] == [["restart"], ["restart"]]
    assert (shown["first"], shown["second"], shown["single"]) == ("segmentation", "detection", None)


@needs_node
def test_the_empty_state_shows_its_texts_action_and_link_and_hides_again():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
        let clicked = 0;
        mod.showEmptyState(s, { title: "T", text: "Body", action: { label: "Go",
          onClick: () => { clicked += 1; } },
                                link: { label: "More", href: "#/x" } });
        const link = s.q("#label-empty-state-link");
        s.q("#label-empty-state-action").onclick();
        const on = { hidden: s.q("#label-empty-state").hidden,
          empty: s.q("#label-layout").hasAttribute("data-empty"),
                     title: s.q("#label-empty-state-title").textContent,
                     text: s.q("#label-empty-state-text").textContent,
                     action: s.q("#label-empty-state-action").textContent, link: link.textContent,
                     href: link.getAttribute("href"), clicked };
        mod.showEmptyState(s, { title: "T2", text: "B2", action: { label: "Go", onClick() {} }, link: null });
        const noLink = link.hidden;
        mod.showEmptyState(s, null);
        return { on, noLink, off: { hidden: s.q("#label-empty-state").hidden,
          empty: s.q("#label-layout").hasAttribute("data-empty") } };
        """,
    )
    assert shown["on"] == {
        "hidden": False,
        "empty": True,
        "title": "T",
        "text": "Body",
        "action": "Go",
        "link": "More",
        "href": "#/x",
        "clicked": 1,
    }
    assert shown["noLink"] is True
    assert shown["off"] == {"hidden": True, "empty": False}


@needs_node
def test_an_empty_to_label_list_points_to_the_suggestions_then_names_the_held_images():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
        s.counts = { held_back: 4 };
        s.learn = { unseen: () => null };
        s.filter = { kind: "to_label", classIds: [] };
        s.reviewFilter = null;
        mod.showListEmpty(s);
        const held = { title: s.q("#label-empty-state-title").textContent,
          text: s.q("#label-empty-state-text").textContent,
                       action: s.q("#label-empty-state-action").textContent,
                       link: s.q("#label-empty-state-link").textContent };
        s.counts = { held_back: 4, to_review: 6 };
        mod.showListEmpty(s);
        const waiting = { title: s.q("#label-empty-state-title").textContent,
          text: s.q("#label-empty-state-text").textContent,
          action: s.q("#label-empty-state-action").textContent,
          link: s.q("#label-empty-state-link").hidden };
        s.counts = { held_back: 0 };
        mod.showListEmpty(s);
        return { held, waiting, done: s.q("#label-empty-state-title").textContent,
          doneLink: s.q("#label-empty-state-link").hidden };
        """,
    )
    assert shown["held"] == {
        "title": "ui.boxes.empty.held.title",
        "text": "ui.boxes.empty.held.text",
        "action": "ui.boxes.empty.held.action",
        "link": "ui.boxes.empty.import_more",
    }
    # suggestions waiting for review come first: the kept images stay kept
    assert shown["waiting"] == {
        "title": "ui.boxes.empty.held.title",
        "text": "ui.review.empty.to_label_waiting",
        "action": "ui.review.empty.show_review",
        "link": True,
    }
    assert shown["done"] == "ui.boxes.empty.done.title"
    assert shown["doneLink"] is True


@needs_node
def test_a_click_on_the_bar_gives_the_keys_back_to_the_image_but_a_key_press_does_not():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
        const complete = add(root, "button", { id: "label-complete" });
        const other = add(root, "button", { id: "label-copy-pick" });
        const where = () => (document.activeElement === s.canvas.element ? "image" : "button");
        const press = (target, detail) => {
          target.focus();
          mod.keysBackToImage(s, { detail, target });
          return where();
        };
        return { click: press(complete, 1), key: press(complete, 0), menu: press(other, 1) };
        """,
    )
    assert shown == {"click": "image", "key": "button", "menu": "button"}


@needs_node
def test_an_image_gone_from_the_project_leaves_the_list_with_the_whole_message_and_the_next_one_opens():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
        globalThis.fetch = () => new Promise(() => undefined);  // the counts are read again, never answered
        s.queue = { remove: (id) => (calls.push(["queue.remove", id]), { index: 1, wasCurrent: true }),
          itemAt: (index) => ({ id: `i${index}` }), select: log("queue.select") };
        mod.imageGone(s, "i9", { code: "image_not_found", params: {}, message: "" });
        return { calls: calls.filter((c) => c[0].startsWith("queue")), toasts: toastTexts() };
        """,
    )
    assert shown["calls"] == [["queue.remove", "i9"], ["queue.select", 1]]
    assert shown["toasts"] == ["ui.label.save.failed"]


def test_saved_waits_for_a_change_on_the_image():
    source = (STATIC_DIR / "js" / "components" / "boxes" / "box-nav.js").read_text(encoding="utf-8")
    assert '.dataset.state !== "error";' in source
    assert "hasLabels" not in source
