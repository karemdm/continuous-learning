import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node, paused_learning

from continuous_learning.web.pages import STATIC_DIR

MODULE = ("components", "label", "label-init.js")

SETUP = """
window.addEventListener = () => {};
window.location = { hash: "" };
globalThis.history = { replaceState: () => {} };
globalThis.fetch = async () => ({
  status: 200, ok: true, headers: { get: () => null }, json: async () => ({}),
});
const screenOf = (over = {}) => {
  const root = document.createElement("div");
  for (const id of ["label-progress", "label-goal"]) {
    const host = document.createElement("div");
    host.setAttribute("id", id);
    root.append(host);
  }
  return {
    root,
    project: { id: "p", type: "classification", goal: null },
    classes: [{ id: "c1", name: "cat", color: "#ff0000" }],
    review: null,
    asked: null,
    ...over,
  };
};
"""


@needs_node
def test_the_progress_line_of_a_type_without_boxes_speaks_of_classes_not_boxes():
    found = dom_run(
        MODULE,
        SETUP
        + """
        const s = screenOf();
        mod.initView(s);
        s.progress.update({ total_images: 10, labeled: 4, unlabeled: 6, per_class: { c1: 4 } });
        const line = s.root.querySelector("#label-progress .progress-text");
        return {
          hint: line.getAttribute("title"),
          inHost: s.root.querySelector("#label-progress").children.length,
          goal: s.root.querySelector("#label-goal").children.length,
          filter: s.filter.kind,
          advance: s.autoAdvance,
        };
        """,
    )
    assert found["hint"] == "ui.label.progress.hint_image"
    assert found["inHost"] == 1 and found["goal"] == 1 and found["advance"] is True
    assert found["filter"] == "to_label"


@needs_node
def test_the_screen_opens_on_what_is_left_to_label_then_to_review_then_the_labeled_images():
    found = dom_run(
        MODULE,
        SETUP
        + """
        const open = screenOf({ review: { to_label: 5, to_review: 0 } });
        const done = screenOf({ review: { to_label: 0, to_review: 0 } });
        const toReview = screenOf({ review: { to_label: 0, to_review: 3 } });
        for (const s of [open, done, toReview]) mod.initView(s);
        return [open, done, toReview].map((s) => s.filter.kind);
        """,
    )
    assert found == ["to_label", "labeled", "review"]


@needs_node
def test_the_learn_panel_of_the_screen_tells_its_review_filter_that_a_learning_is_paused():
    told = dom_run(
        MODULE,
        SETUP
        + paused_learning("classification")
        + """
        const quiet = () => new Proxy(function () {}, {
          get: (target, key) => (key === Symbol.toPrimitive ? () => 0 : key === "then" ? undefined : quiet()),
          apply: () => quiet(),
        });
        const nodes = new Map();
        const root = { querySelector: (selector) => {
          if (!nodes.has(selector)) nodes.set(selector, document.createElement("div"));
          return nodes.get(selector);
        } };
        document.createElement("div").append(root.querySelector("#label-flag-badge"));
        const told = [];
        const base = {
          root, signal: new AbortController().signal, project: { id: "p", type: "classification" },
          classes: [], summary: { per_class: {} }, canvas: { element: document.createElement("div") },
          reviewFilter: { setLearning: () => {}, setModel: () => {}, setPaused: (on) => told.push(on) },
        };
        const s = new Proxy(base, {
          get: (t, k) => (k in t ? t[k] : quiet()),
          set: (t, k, v) => (t[k] = v, true),
        });
        mod.buildPanels(s);
        for (let i = 0; i < 20; i += 1) await new Promise((done) => setTimeout(done, 0));
        return told;
        """,
    )
    assert told == [False, True]


def test_the_hints_of_classification_and_anomaly_speak_of_classes_not_boxes():
    for language in ("en", "pt"):
        texts = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8"))
        for key in ("ui.label.progress.hint_image", "ui.picker.count_hint_image"):
            lowered = texts[key].lower()
            assert not any(word in lowered for word in ("box", "caixa", "complet")), key
