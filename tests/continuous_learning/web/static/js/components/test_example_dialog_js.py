# ruff: noqa: E501 (lines of JavaScript)
import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import STATIC_DIR, needs_node

from continuous_learning.core.errors import texts

MODULE = ("components", "example-dialog.js")
PANEL_URL = json.dumps(STATIC_DIR.joinpath("js", "components", "compare-panel.js").as_uri())

JOBS = """
const fast = globalThis.setTimeout;
window.setTimeout = (fn, _ms, ...args) => fast(fn, 1, ...args);
window.clearTimeout = clearTimeout;
const region = document.createElement("div");
region.setAttribute("id", "toasts");
document.body.append(region);
globalThis.MutationObserver = class { observe() {} disconnect() {} };
const asked = [];
let state = "running";
const answers = {};
globalThis.fetch = async (url, init) => {
  const path = String(url);
  asked.push(`${init?.method ?? "GET"} ${path}`);
  const found = Object.entries(answers).find(([start]) => path.startsWith(start));
  const cancelAsked = asked.some((line) => line.startsWith("POST /api/jobs/j1/cancel"));
  const answer = found ? found[1] : { id: "j1", state, cancel_requested: cancelAsked && state === "running", progress: { done: 1, total: 4 } };
  return { ok: true, status: 200, headers: new Headers(), json: async () => (typeof answer === "function" ? answer() : answer) };
};
const settle = async (n = 6) => { for (let i = 0; i < n; i += 1) await new Promise((done) => fast(done, 2)); };
"""


@needs_node
def test_cancelling_a_download_says_so_at_once_and_keeps_the_button_off_until_it_ends():
    shown = dom_run(
        MODULE,
        JOBS
        + """
        answers["/api/examples/e1/download"] = { id: "j1" };
        answers["/api/examples"] = { examples: [{ id: "e1", ready: false, name: { en: "Cats" }, description: { en: "d" }, images: 4, classes: ["a"], author: "x", source: "#", licence: "MIT", licence_url: "#" }] };
        await mod.openExampleDialog();
        document.querySelector("[data-example-start]").click();
        await settle();
        const progress = document.querySelector("[data-example-progress]");
        const button = progress.closest("dialog").querySelector(".dialog-foot .btn");
        button.click();
        await settle();
        const during = { text: progress.querySelector("[role=status]").textContent, button: button.textContent, disabled: button.disabled };
        state = "cancelled";
        await settle();
        return { during, after: document.body.contains(progress), asked: asked.filter((line) => line.includes("/cancel") || line.includes("/project")) };
        """,
    )
    assert shown["during"] == {
        "text": "ui.example.progress.cancelling",
        "button": "ui.example.progress.cancelling",
        "disabled": True,
    }
    assert shown["after"] is False and shown["asked"] == ["POST /api/jobs/j1/cancel"]  # no project is made


@needs_node
def test_cancelling_a_comparison_says_so_at_once_and_keeps_its_button_off():
    shown = dom_run(
        MODULE,
        JOBS
        + """
        Object.defineProperty(Element.prototype, "options", { get() { return this.children.filter((node) => node.localName === "option"); } });
        answers["/api/projects/p1/models/compare"] = { job: { id: "j1", state: "queued" } };
        const panels = await import("""
        + PANEL_URL
        + """);
        const card = (number) => ({ number, type: "detection", measure: { status: "measured", n: { images: 10 } } });
        const panel = panels.createComparePanel({ project: { id: "p1", type: "detection", classes: [] }, base: "/api/projects/p1", families: [], info: () => ({ models: [card(1), card(2)] }) });
        document.body.append(panel.element);
        await settle();
        const cancel = () => panel.element.querySelectorAll("button").find((button) => button.textContent.startsWith("ui.models.compare.cancel"));
        cancel().click();
        await settle();
        return { text: cancel().textContent, disabled: cancel().disabled, asked: asked.filter((line) => line.includes("/cancel")).slice(0, 1) };
        """,
    )
    assert shown == {
        "text": "ui.models.compare.cancelling",
        "disabled": True,
        "asked": ["POST /api/jobs/j1/cancel"],
    }


def test_every_job_has_its_cancelling_words():
    for lang in ("pt", "en"):
        for key in ("ui.example.progress", "ui.models.compare", "ui.evaluate.box.measure"):
            assert texts(lang)[f"{key}_cancelling" if key.endswith("measure") else f"{key}.cancelling"]


def test_the_card_does_not_ask_for_consent_the_dialog_that_shows_the_size_does():
    for language in ("en", "pt"):
        words = texts(language)
        assert words["ui.example.download"] != words["ui.example.consent.accept"]
    assert (
        "agree" not in texts("en")["ui.example.intro"] and "concordar" not in texts("pt")["ui.example.intro"]
    )
