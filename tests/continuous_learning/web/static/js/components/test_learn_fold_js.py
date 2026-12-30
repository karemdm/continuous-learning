# ruff: noqa: E501 (lines of JavaScript)
import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

from continuous_learning.web.pages import STATIC_DIR

SERVER = """
const toasts = document.createElement("div");
toasts.setAttribute("id", "toasts");
document.body.append(toasts);
const requests = [];
const card = (number) => ({ number, family: "f1", variant: "v1", head: "linear", support: { n: 10 }, measure: { status: "none", n: 0 } });
const info = { models: [card(2), card(1)], current: 2, state: { can_learn: true, classes_ready: 2, new_since_last: 0, per_class: {}, min_classes: 2 } };
globalThis.fetch = async (url, init = {}) => {
  const path = String(url);
  requests.push(`${init.method ?? "GET"} ${path}`);
  const body = path.endsWith("/current") ? { job: null } : path.startsWith("/api/families") ? { families: [{ id: "f1", functionality: "classification", variants: [] }] }
    : path.includes("/api/jobs?") ? { jobs: [] } : info;
  return { ok: true, status: 200, json: async () => body, headers: new Headers() };
};
const settle = async () => { for (let i = 0; i < 20; i += 1) await tick(); };
const foot = () => [...document.querySelector("dialog").querySelector(".dialog-foot").querySelectorAll("button")];
// open Change version, choose version 1 and confirm it in the Make current dialog
const switchTo = async (button) => {
  button.click();
  const choices = document.querySelectorAll(".version-choice");
  const marked = choices.map((choice) => choice.disabled);
  choices[1].click();
  const asked = document.querySelector("dialog").textContent.includes("ui.models.current.title");
  foot().at(-1).click();
  await settle();
  return { marked, asked };
};
"""


@needs_node
def test_change_version_makes_an_earlier_version_current_with_the_make_current_flow():
    """No second way to make a version current: the dialog and the route of Models > Versions."""
    shown = dom_run(
        ("components", "learn-fold.js"),
        SERVER
        + """
        let changed = 0;
        const switcher = mod.createVersionSwitch({ base: "/api/projects/p1/types/classification", signal: new AbortController().signal, families: () => [], onChanged: async () => { changed += 1; } });
        document.body.append(switcher.element);
        switcher.update({ models: [card(1)], current: 1 }, false);
        const one = switcher.element.hidden;
        switcher.update(info, false);
        const flow = await switchTo(switcher.element);
        return { one, shown: switcher.element.hidden, ...flow, requests, changed };
        """,
    )
    assert shown["one"] is True and shown["shown"] is False
    assert shown["marked"] == [True, False]  # the current version cannot be chosen
    assert shown["asked"] is True and shown["changed"] == 1
    assert shown["requests"] == [
        "POST /api/projects/p1/types/classification/models/1/current",
        "GET /api/projects/p1/types/classification/models",  # the toast offers to suggest on new images
    ]


@needs_node
def test_the_model_line_says_when_an_earlier_version_writes_the_suggestions():
    shown = dom_run(
        ("components", "learn-fold.js"),
        """
        const models = [{ number: 4 }, { number: 3 }];
        return [mod.earlierText({ models, current: 3 }), mod.earlierText({ models, current: 4 }), mod.earlierText({ models, current: null }), mod.earlierText(null)];
        """,
    )
    assert shown == ["ui.learn.switch.earlier", "", "", ""]
    for name in ("en", "pt"):
        words = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{name}.json").read_text(encoding="utf-8"))
        assert "{newest}" in words["ui.learn.switch.earlier"] and words["ui.learn.switch"]


@needs_node
def test_the_model_line_names_the_newest_as_current_and_a_clearly_better_version():
    # nothing pinned: the newest suggests, so it is the current one; an older one measures clearly better
    shown = dom_run(
        ("components", "learn-fold.js"),
        """
        const measured = (number, value, low, high) => ({ number, measure: { status: "measured", primary: "macro_f1", n: 36, macro_f1: { value, low, high } } });
        const models = [measured(10, 0.52, 0.37, 0.66), measured(9, 1, 0.9, 1), measured(8, 0.7, 0.6, 0.8)];
        const info = { models, current: null, suggesting: 10 };
        return [mod.suggestingOf(info), mod.earlierText(info), mod.betterLine(info), mod.betterLine({ models, suggesting: 9 })];
        """,
    )
    assert shown == [10, "", "ui.learn.switch.better", ""]


@needs_node
def test_the_model_line_of_data_and_label_reads_the_suggestions_again_after_a_change_of_version():
    shown = dom_run(
        ("components", "learn-panel.js"),
        SERVER
        + """
        const learned = [];
        const panel = mod.createLearnPanel({ projectId: "p1", type: "classification", signal: new AbortController().signal, onLearned: (result) => learned.push(result), fold: true, autoLearn: false });
        document.body.append(panel.button, panel.card);
        await settle();
        const row = panel.card.querySelector(".learn-fold-row");
        await switchTo(row.querySelector(".learn-switch"));
        return { inRow: Boolean(row.querySelector("details.learn-fold")), learned };
        """,
    )
    assert shown == {"inRow": True, "learned": [None]}
