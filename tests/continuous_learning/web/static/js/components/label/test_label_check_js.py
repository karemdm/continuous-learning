# ruff: noqa: E501 (lines of JavaScript)
import json

import pytest
from tests.continuous_learning.web.dom_stub import dom_run, page_script
from tests.continuous_learning.web.page_helpers import label_fixture, needs_node, read_static

from continuous_learning.web.pages import STATIC_DIR

MODULE = ("components", "label", "label-check.js")
SCREENS = {
    "classification": ("components", "label", "label-screen.js"),
    "detection": ("components", "boxes", "box-screen.js"),
}
JS = STATIC_DIR / "js"
URLS = {
    name: json.dumps(JS.joinpath(*path).as_uri())
    for name, path in {
        "links": ("components", "mark-links.js"),
        "scope": ("components", "review", "review-scope.js"),
        "filter": ("shell", "image-filter.js"),
        "project": ("shell", "current-project.js"),
    }.items()
}

# a screen in "Check labels" over three labeled images: the queue, the review filter and what the screen does
SCREEN = """
globalThis.location = { hash: "" };
globalThis.history = { replaceState() {} };
const toasts = document.createElement("div");
toasts.setAttribute("id", "toasts");
document.body.append(toasts);
const log = [];
globalThis.fetch = async (url, init = {}) => {
  const path = String(url);
  if (init.method === "POST") log.push(`${path.split("/").slice(-2).join("/")} ${JSON.parse(init.body).ids}`);
  const body = path.endsWith("/marks") ? { not_checked: 2, flagged: 0 } : {};
  return { ok: true, status: 200, json: async () => body, headers: new Headers() };
};
const settle = async () => { for (let i = 0; i < 10; i += 1) await tick(); };
const items = ["a", "b", "c"].map((id) => ({ id, checked_at: null }));
let at = 0;
const queue = {
  itemAt: (i) => items[i] ?? null, loadMore: async () => {}, current: () => items[at] ?? null,
  select: (i) => { at = i; log.push(`show ${items[i].id}`); }, indexOfId: (id) => items.findIndex((item) => item.id === id),
  remove: (id) => { const index = queue.indexOfId(id); items.splice(index, 1); return { index, wasCurrent: index === at }; },
  restore: (image, index) => { items.splice(index, 0, image); return index; },
  state: () => ({ total: items.length }), reload() {}, move(step) { at += step; },
};
const screen = {
  showImage: (s, index) => log.push(`show ${index}`), showEmpty: (s, text, action) => log.push(`empty ${text} ${action?.label ?? "none"}`),
  chooseReview() {}, refreshSummary() {}, labeled: () => true, settle: async (s, image) => { await tick(); log.push(`settled ${image.id}`); },
  name: (s, image) => image.id, help: () => "help", hint: () => "hint",
};
const root = document.createElement("div");
const layout = document.createElement("div");
layout.setAttribute("id", "label-layout");
root.append(layout);
const upper = document.createElement("div");
upper.className = "review-row-upper";
const review = document.createElement("div");
review.append(upper);
const s = { root, queue, classes: [], project: { id: "p1", type: "detection" }, base: "/api/projects/p1/types/detection", signal: new AbortController().signal,
  filter: { kind: "labeled", classIds: [] }, reviewFilter: { element: review, set() {} }, filters: { set() {} }, canvas: { element: document.createElement("div") } };
mod.buildCheck(s, screen);
"""


@needs_node
def test_check_labels_saves_a_change_on_its_way_then_checks_and_opens_the_next_image():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
        mod.enterCheck(s, "all");
        const button = upper.querySelector(".label-check-open").getAttribute("aria-pressed");
        await mod.confirmCheck(s);
        await settle();
        const after = [...log];
        const checked = items.map((item) => item.id);
        const undo = [...toasts.querySelectorAll("button")].find((b) => b.textContent === "ui.label.undo");
        undo.click();
        await settle();
        return { button, after, checked, back: items.map((item) => item.id), undone: log.slice(after.length), bar: root.querySelector(".label-check").hidden };
        """,
    )
    assert shown["button"] == "true" and shown["bar"] is False
    # a change on its way is saved before the check; the next image takes the place of the checked one
    assert shown["after"] == ["settled a", "checked/add a", "show b"]
    assert shown["checked"] == ["b", "c"]
    assert shown["undone"] == ["checked/remove a", "show a"] and shown["back"] == ["a", "b", "c"]


@needs_node
def test_the_end_of_the_walk_offers_the_labels_still_waiting_elsewhere_and_leaves_stop_to_the_bar():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
        mod.enterCheck(s, "flagged");
        await settle();
        mod.showCheckEnd(s);
        const flagged = log.at(-1);
        mod.enterCheck(s, "all");
        await settle();
        mod.showCheckEnd(s);
        return [flagged, log.at(-1)];
        """,
    )
    assert shown == ["empty ui.check.empty ui.check.check_all", "empty ui.check.empty none"]


@needs_node
def test_the_bar_keeps_one_row_its_keys_in_the_tooltips_and_the_sentence_behind_its_question_mark():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
        items[1].flag = { note: "", at: "2026-12-01T10:00:00Z" };
        mod.enterCheck(s, "all");
        const bar = root.querySelector(".label-check");
        const help = bar.querySelector(".label-check-help");
        const hint = bar.querySelector(".label-check-hint");
        const closed = hint.hidden;
        help.click();
        const pressed = () => bar.querySelector(".label-check-flag").getAttribute("aria-pressed");
        const first = pressed();
        at = 1;
        mod.paintCheck(s);
        return { rows: [...bar.children].map((child) => child.className), keys: bar.querySelectorAll("kbd").length,
          titles: [bar.querySelector(".label-check-confirm").title, bar.querySelector(".label-check-flag").title],
          help: [help.title, help.getAttribute("aria-label")], hint: [closed, hint.hidden, hint.textContent],
          flag: [first, pressed()] };
        """,
    )
    assert shown["rows"] == [
        "label-check-title",
        "label-check-pick",
        "label-check-count",
        "label-check-actions",
    ]
    assert shown["keys"] == 0 and shown["titles"] == ["ui.check.confirm_key", "ui.check.flag_key"]
    assert shown["help"] == ["hint", "ui.check.help"] and shown["hint"] == [True, False, "hint"]
    assert shown["flag"] == ["false", "true"]  # Flag looks pressed on a flagged image


@needs_node
def test_the_button_hides_while_nothing_waits_for_a_check_and_nothing_is_flagged():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
        const button = upper.querySelector(".label-check-open");
        const unread = button.hidden;
        const seen = [];
        for (const counts of [
          { labeled: 0, not_checked: 0, flagged: 0 },
          { labeled: 3, not_checked: 0, flagged: 0 },
          { labeled: 3, not_checked: 2, flagged: 0 },
          { labeled: 3, not_checked: 0, flagged: 1 },
        ]) {
          s.check.counts = counts;
          mod.paintCheck(s);
          seen.push(button.hidden);
        }
        return [unread, ...seen];
        """,
    )
    assert shown == [False, True, True, False, False]


@needs_node
def test_overview_starts_the_walk_and_label_opens_on_it():
    shown = dom_run(
        ("components", "labels-card.js"),
        f"""
        globalThis.location = {{ hash: "" }};
        const links = await import({URLS["links"]});
        const scope = await import({URLS["scope"]});
        const filter = await import({URLS["filter"]});
        const project = await import({URLS["project"]});
        project.setCurrentProject({{ id: "p1", name: "P" }});
        const row = (kind, name, count, link) => ({{ name, link }});
        const rows = links.markRows({{ not_checked: 4, flagged: 0 }}, {{ id: "p1", type: "detection" }}, row);
        [rows[0].link].flat().find((item) => item.text === "ui.check.open").onClick();
        const asked = filter.takeRequestedReview("p1");
        return {{ hash: location.hash, asked, filter: scope.askedFilter({{ classIds: ["c1"] }}, asked) }};
        """,
    )
    assert shown["hash"].endswith("/label")
    assert shown["asked"] == {"segment": None, "level": None, "includeReference": False, "check": "all"}
    assert shown["filter"] == {"kind": "checking", "classIds": [], "flagged": False}


@needs_node
def test_the_screen_of_boxes_polygons_and_masks_walks_the_labels_with_the_same_module():
    walk = dom_run(
        ("components", "boxes", "box-screen.js"),
        page_script()
        + label_fixture("detection")
        + """
        const box = { id: "b1", class_id: "c1", x: 1, y: 1, w: 10, h: 10, source: "human" };
        const root = await openLabel(labelRoutes({
          pictures: PICTURES.map((image) => ({ ...image, boxes: 1, complete: true })),
          summary: { labeled: 3, unlabeled: 0, complete: 3 },
          over: {
            [`${BASE}/marks`]: { not_checked: 3, flagged: 0, marks: [] },
            [`POST ${BASE}/checked/add`]: {},
            [`GET ${BASE}/labels/*`]: { rev: 1, boxes: [box], complete: true, absent: [] },
          },
        }));
        root.querySelector(".label-check-open").click();
        await settle();
        const hint = root.querySelector("#label-check-hint").textContent;
        root.querySelector(".label-check-confirm").click();
        await settle();
        const checked = calls.filter((call) => call.method === "POST").map((call) => [call.url, call.body.ids]);
        return [hint, checked, calls.at(-1).url];
        """,
    )
    hint, checked, last = walk
    assert hint == "ui.boxes.check.hint"  # the words of the screen of shapes
    assert checked == [["/api/projects/p0001/types/detection/checked/add", ["i0001"]]]  # saved, then checked
    assert "i0001" not in last  # the next image opened


@needs_node
@pytest.mark.parametrize("kind", ["classification", "detection"])
def test_both_screens_walk_the_labels_to_the_end_and_say_so(kind):
    """The bar follows the queue (a checked image leaves it), the walk ends in the empty state, a new language repaints it."""
    shown = dom_run(
        SCREENS[kind],
        page_script()
        + label_fixture(kind)
        + """
        const checked = new Set();
        const labeled = (image) => ({ ...image, boxes: 1, complete: true, label: { class_id: "c1" }, class_id: "c1" });
        const box = { id: "b1", class_id: "c1", x: 1, y: 1, w: 10, h: 10, source: "human" };
        const root = await openLabel(labelRoutes({
          pictures: PICTURES.map(labeled),
          summary: { labeled: 3, unlabeled: 0, complete: 3 },
          over: {
            [`${BASE}/marks`]: { not_checked: 3, flagged: 0, marks: [] },
            [`POST ${BASE}/checked/add`]: ({ body }) => { body.ids.forEach((id) => checked.add(id)); return {}; },
            "/api/projects/p0001/images": ({ url }) => {
              const left = url.includes("checked=false") ? PICTURES.filter((p) => !checked.has(p.id)) : PICTURES;
              return { total: left.length, offset: 0, items: left.map(labeled) };
            },
            [`GET ${BASE}/labels/*`]: { rev: 1, boxes: [box], complete: true, absent: [], class_id: "c1" },
          },
        }));
        const q = (selector) => root.querySelector(selector);
        const fill = () => q(".label-check-fill").style.width;
        q(".label-check-open").click();
        await settle();
        const walked = [fill()];
        q(".label-check-confirm").click();
        await settle();
        walked.push(fill());
        const title = q(".label-check-title");
        title.textContent = "";
        document.dispatchEvent(new Event("cl:language"));
        const repainted = title.textContent;
        for (let k = 0; k < 2; k++) {
          q(".label-check-confirm").click();
          await settle();
        }
        return { walked, repainted, end: [q("#label-empty-state").hidden, q("#label-empty-state-text").textContent, fill()] };
        """,
    )
    assert shown["walked"] == ["0%", "33%"]  # each confirmed image moves the bar
    assert shown["repainted"] == "ui.check.title"
    assert shown["end"] == [False, "ui.check.end", "100%"]


def test_the_screen_of_boxes_keeps_the_walk_in_step_with_its_marks():
    # the paths inside the screen of shapes the runs above do not take
    hooks = read_static("js", "components", "boxes", "box-hooks.js")
    assert 'checkScopeChanged(s);  // "Check labels" walks the classes chosen now' in hooks
    # a change to the label takes Checked off at once, before the save (the server drops it with the new rev)
    marks = read_static("js", "components", "boxes", "box-marks.js")
    assert marks.count("uncheck(s, image.id);") == 3 and "if (uncheck(s, imageId) &&" in marks
    assert marks.index("uncheck(s, image.id);\n  s.session.change(") > 0
    assert "export function drawLabels(" not in read_static("js", "components", "project-summary.js")


@needs_node
def test_stopping_the_walk_shows_the_labeled_images_at_the_image_on_screen():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
        const asked = [];
        screen.chooseReview = (_s, next, keep) => asked.push([next, keep]);
        queue.index = () => at;
        mod.enterCheck(s, "all");
        at = 2;
        mod.leaveCheck(s);
        return asked;
        """,
    )
    assert shown == [[{"segment": "labeled", "level": None}, {"id": "c", "index": 2}]]


@needs_node
def test_ctrl_z_takes_back_the_confirms_last_first_and_a_confirm_undone_by_its_message_only_once():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
        mod.enterCheck(s, "all");
        await mod.confirmCheck(s);
        await settle();
        await mod.confirmCheck(s);
        await settle();
        const start = log.length;
        const first = mod.undoLastCheck(s);
        await settle();
        const back = items.map((item) => item.id);
        const second = mod.undoLastCheck(s);
        await settle();
        const undone = log.slice(start);
        const done = s.check.done;
        const third = mod.undoLastCheck(s);
        await mod.confirmCheck(s);
        await settle();
        [...toasts.querySelectorAll("button")].find((b) => b.textContent === "ui.label.undo").click();
        await settle();
        return { first, second, third, back, undone, done, again: mod.undoLastCheck(s), end: items.map((item) => item.id) };
        """,
    )
    assert shown["first"] is True and shown["back"] == ["b", "c"] and shown["second"] is True
    assert shown["undone"] == ["checked/remove b", "show b", "checked/remove a", "show a"]
    assert shown["done"] == 0
    # nothing left; a confirm undone by the Undo of its message is not taken back again by Ctrl + Z
    assert shown["third"] is False and shown["again"] is False and shown["end"] == ["a", "b", "c"]


@needs_node
def test_an_undone_class_change_brings_its_image_back_to_the_walk_but_not_to_a_new_walk():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
        mod.enterCheck(s, "all");
        await mod.checkChanged(s, items[0]);
        await settle();
        mod.bringBack(s, "a");
        const back = items.map((item) => item.id);
        await mod.checkChanged(s, items[0]);
        await settle();
        mod.enterCheck(s, "all");
        mod.bringBack(s, "a");
        return { back, toasts: toasts.textContent, other: items.map((item) => item.id) };
        """,
    )
    assert shown["back"] == ["a", "b", "c"] and shown["toasts"] == ""
    assert shown["other"] == ["b", "c"]


@needs_node
def test_a_flag_checks_the_image_and_one_ctrl_z_takes_the_flag_and_the_check_back():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
        s.flag = { show() {} };
        globalThis.fetch = async (url, init = {}) => {
          const path = String(url);
          if (init.method === "POST") log.push(`${path.split("/").slice(-2).join("/")} ${JSON.parse(init.body).ids}`);
          const body = path.endsWith("/marks") ? { not_checked: 2, flagged: 1 } : path.includes("flag") ? { ids: ["a"] } : {};
          return { ok: true, status: 200, json: async () => body, headers: new Headers() };
        };
        mod.enterCheck(s, "all");
        const checks = s.flagChecks(items[0]);
        items[0].flag = { note: "", at: "2026-12-01T10:00:00Z" };
        await s.onFlagged({ kind: "add", ids: ["a"] });
        await settle();
        const after = { log: [...log], walk: items.map((item) => item.id), done: s.check.done, toast: toasts.textContent };
        const start = log.length;
        mod.undoLastCheck(s);
        await settle();
        return { checks, after, undone: log.slice(start), back: items.map((item) => item.id), flag: items[0].flag, done: s.check.done };
        """,
    )
    assert shown["checks"] is True
    assert "checked/add a" in shown["after"]["log"] and shown["after"]["walk"] == ["b", "c"]
    assert shown["after"]["done"] == 1 and "ui.check.flagged" in shown["after"]["toast"]
    assert shown["undone"][:3] == ["checked/remove a", "show a", "flags/remove a"]
    assert shown["back"] == ["a", "b", "c"] and shown["flag"] is None and shown["done"] == 0


@needs_node
def test_a_new_class_filter_counts_the_walk_from_zero():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
        mod.enterCheck(s, "all");
        await mod.confirmCheck(s);
        await settle();
        const before = s.check.done;
        s.filter = { kind: "checking", classIds: ["c1"], flagged: false };
        mod.checkScopeChanged(s);
        return { before, after: s.check.done, undo: mod.undoLastCheck(s) };
        """,
    )
    assert shown == {"before": 1, "after": 0, "undo": False}
