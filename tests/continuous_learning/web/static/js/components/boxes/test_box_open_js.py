from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import STATIC_DIR, needs_node

MODULE = ("components", "boxes", "box-open.js")

SCREEN = """
globalThis.location = { hash: "#/p/p1/label" };
const urls = [];
const answers = {
  summary: { total_images: 6, labeled: 2, per_class: {}, reference: { total: 0 },
             suggestions: { to_label: 4, to_review: 1, labeled: 2, model: 5 }, status: { ok: 1 } },
  tasks: { tasks: [{ id: 3 }] },
};
globalThis.fetch = async (url) => {
  urls.push(url);
  const body = url.includes("/tasks") ? answers.tasks : answers.summary;
  if (answers.fail && url.includes("labels/summary")) {
    return { ok: false, status: 500, headers: new Headers(), json: async () => ({ detail: "disk full",
      code: "boom" }) };
  }
  return { ok: true, status: 200, headers: new Headers(), json: async () => body };
};
const root = document.createElement("div");
for (const id of ["label-loading", "label-error", "label-error-text", "label-error-link",
  "label-empty", "label-empty-title", "label-empty-text", "label-empty-link"]) {
  const node = document.createElement("div");
  node.id = id;
  root.append(node);
}
root.querySelector("#label-empty").hidden = true;
const s = {
  root,
  q: (selector) => root.querySelector(selector),
  project: { id: "p1", type: "detection" },
  base: "/api/projects/p1/types/detection",
  classes: [{ id: "c1", name: "Car" }, { id: "c2", name: "Bus" }],
  classIds: [],
  scope: null,
  scopeMemory: "label_scope_p1",
  orderKey: "label_order.p1.detection",
  segmentKey: "label_segment.p1.detection",
  fillKey: "box_fill_p1",
  shaped: false,
  signal: new AbortController().signal,
  tasks: [],
  includeHeld: false,
  order: "default",
};
"""


@needs_node
def test_opening_the_whole_project_reads_the_tasks_and_one_summary_and_lets_the_screen_go_on():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
        const go = await mod.openScope(s);
        return { go, urls, tasks: s.tasks, counts: s.counts, total: s.summary.total_images,
                 unlabeled: s.summary.unlabeled, loading: s.q("#label-loading").hidden };
        """,
    )
    assert shown["go"] is True
    assert shown["urls"][0] == "/api/projects/p1/tasks?type=detection"
    assert len(shown["urls"]) == 2 and "/labels/summary?" in shown["urls"][1]
    assert shown["tasks"] == [{"id": 3}]
    assert shown["counts"] == {"to_label": 4, "to_review": 1, "labeled": 2, "model": 5, "status": {"ok": 1}}
    assert (shown["total"], shown["unlabeled"], shown["loading"]) == (6, 4, True)


@needs_node
def test_a_remembered_scope_that_still_exists_is_opened_by_replacing_the_address():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
        const replaced = [];
        globalThis.location = { hash: "#/p/p1/label", replace: (href) => replaced.push(href) };
        answers.summary.scope = { total_images: 2, labeled: 1, per_class: {}, references: 0 };
        localStorage.setItem("cl.project", "p1");
        localStorage.setItem("cl.label_scope_p1", "3");
        const go = await mod.openScope(s);
        return { go, replaced };
        """,
    )
    assert shown == {"go": False, "replaced": ["#/p/p1/label/3"]}


@needs_node
def test_a_scope_that_comes_with_the_page_does_not_change_the_one_the_person_chose():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
        localStorage.setItem("cl.label_scope_p1", "project");
        s.scope = { task: 3, job: 8 };
        s.scopeInfo = null;
        answers.summary.total_images = 0;
        await mod.openScope(s).catch(() => "failed");
        return localStorage.getItem("cl.label_scope_p1");
        """,
    )
    assert shown == "project"


@needs_node
def test_an_error_while_reading_the_numbers_shows_the_message_and_stops_the_screen():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
        answers.fail = true;
        const go = await mod.openScope(s);
        return { go, text: s.q("#label-error-text").textContent, errorHidden: s.q("#label-error").hidden,
                 loading: s.q("#label-loading").hidden };
        """,
    )
    assert shown == {
        "go": False,
        "text": "disk full",
        "errorHidden": False,
        "loading": True,
    }


@needs_node
def test_a_project_without_classes_or_images_shows_the_empty_state_with_a_link():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
        s.classes = [];
        const noClasses = { go: await mod.openScope(s), title: s.q("#label-empty-title").textContent,
                            text: s.q("#label-empty-text").textContent,
                            link: s.q("#label-empty-link").textContent,
                            hidden: s.q("#label-empty").hidden };
        s.classes = [{ id: "c1" }];
        s.q("#label-empty").hidden = true;
        answers.summary.total_images = 0;
        const noImages = { go: await mod.openScope(s), text: s.q("#label-empty-text").textContent,
                           link: s.q("#label-empty-link").textContent, hidden: s.q("#label-empty").hidden };
        s.classes = [];
        s.q("#label-empty").hidden = true;
        const neither = { go: await mod.openScope(s), text: s.q("#label-empty-text").textContent };
        return { noClasses, noImages, neither };
        """,
    )
    assert shown["neither"]["text"] == "ui.label.nothing_yet"
    source = (STATIC_DIR / "js" / "components" / "boxes" / "box-open.js").read_text(encoding="utf-8")
    assert 'sectionHref("settings", null, null, { focus: "classes" })' in source
    assert shown["noClasses"]["go"] is False and shown["noClasses"]["hidden"] is False
    assert shown["noClasses"]["text"] == "ui.label.no_classes"
    assert shown["noClasses"]["link"] == "ui.label.go_project"
    assert shown["noImages"] == {
        "go": False,
        "text": "ui.label.no_images",
        "link": "ui.label.go_data",
        "hidden": False,
    }


@needs_node
def test_the_review_starts_from_the_saved_order_segment_fill_and_auto_advance():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
        localStorage.setItem("cl.label_order.p1.detection", "useful");
        localStorage.setItem("cl.label_segment.p1.detection", "review");
        localStorage.setItem("cl.box_fill_p1", "40");
        localStorage.setItem("cl.label_auto_advance", "off");
        s.asked = null;
        s.counts = { to_label: 2, to_review: 3, labeled: 1, model: 7 };
        mod.initReview(s);
        return { order: s.order, kind: s.filter.kind, filterOrder: s.filter.order, model: s.loadedModel,
                 currentId: s.currentId, fill: s.fill, auto: s.autoAdvance };
        """,
    )
    assert shown == {
        "order": "useful",
        "kind": "review",
        "filterOrder": "useful",
        "model": 7,
        "currentId": "c1",
        "fill": 40,
        "auto": False,
    }


@needs_node
def test_the_review_starts_with_defaults_and_follows_a_request_of_another_page():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
        s.asked = null;
        s.counts = null;
        s.shaped = true;
        mod.initReview(s);
        const plain = { order: s.order, kind: s.filter.kind, fill: s.fill, auto: s.autoAdvance,
          model: s.loadedModel };
        s.asked = { segment: "review", level: "likely" };
        s.counts = { to_label: 2, to_review: 3, labeled: 1 };
        mod.initReview(s);
        return { plain, asked: { kind: s.filter.kind, level: s.filter.level } };
        """,
    )
    assert shown["plain"] == {"order": "default", "kind": "to_label", "fill": 20, "auto": True, "model": None}
    assert shown["asked"] == {"kind": "review", "level": "likely"}
