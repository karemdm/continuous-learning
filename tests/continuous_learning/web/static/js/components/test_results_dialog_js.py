# ruff: noqa: E501 (lines of JavaScript)
import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node, read_static

from continuous_learning.web.pages import STATIC_DIR

MODULE = ("components", "results-dialog.js")

DIALOG = """
const toasts = document.createElement("div");
toasts.id = "toasts";
document.body.append(toasts);
const requests = [];
globalThis.fetch = async (url, init = {}) => {
  requests.push([init.method, String(url), JSON.parse(init.body)]);
  return { ok: true, status: 200, json: async () => ({ id: "j1" }), headers: new Headers() };
};
const started = [];
const open = (options) => {
  mod.openResultsDialog({ project: { id: "p1", name: "Cats", type: "classification" }, onStarted: (job) => started.push(job.id), ...options });
  const dialog = [...document.querySelectorAll("dialog")].at(-1);
  dialog.querySelector("#results-folder").value = "/out";
  return dialog;
};
"""


@needs_node
def test_the_results_dialog_posts_the_scope_the_task_and_the_type():
    shown = dom_run(
        MODULE,
        DIALOG
        + """
        const dialog = open({ selected: ["i1", "i2"], task: { id: 3, name: "T" } });
        const scope = dialog.querySelector("#results-scope-selected").checked;
        dialog.querySelector(".dialog-foot .btn-primary").click();
        await tick();
        await tick();
        const all = open({});
        const none = all.querySelector("#results-scope-selected").disabled;
        all.querySelector(".dialog-foot .btn-primary").click();
        await tick();
        await tick();
        return { scope, none, requests: requests.map(([method, url, body]) => [method, url, { ...body, confirmed: undefined }]), started };
        """,
    )
    assert shown["scope"] is True and shown["none"] is True
    assert shown["requests"] == [
        [
            "POST",
            "/api/projects/p1/export/results",
            {"scope": "selected", "type": "classification", "ids": ["i1", "i2"], "task": 3, "folder": "/out"},
        ],
        [
            "POST",
            "/api/projects/p1/export/results",
            {"scope": "all", "type": "classification", "folder": "/out"},
        ],
    ]
    assert shown["started"] == ["j1", "j1"]


@needs_node
def test_with_no_current_version_the_results_dialog_says_to_learn_first_and_cannot_start():
    shown = dom_run(
        MODULE,
        DIALOG
        + """
        mod.openResultsDialog({ project: { id: "p1", name: "Cats", type: "classification" }, onStarted() {}, hasModel: false });
        const dialog = [...document.querySelectorAll("dialog")].at(-1);
        return { folder: dialog.querySelector("#results-folder") !== null, start: dialog.querySelector(".dialog-foot .btn-primary") !== null,
          text: dialog.textContent.includes("ui.review.learn_first") };
        """,
    )
    assert shown == {"folder": False, "start": False, "text": True}
    menus = read_static("js", "components", "data", "data-menus.js")
    assert "hasModel: s.currentModel !== null" in menus


@needs_node
def test_the_results_dialog_says_what_each_type_writes_in_both_languages():
    shown = dom_run(
        MODULE,
        DIALOG
        + """
        const dialog = open({});
        return { keys: ["classification", "anomaly", "detection", "segmentation"].map(mod.writtenKey),
          shown: [dialog.querySelector("h2")?.textContent, dialog.querySelector(".export-written").textContent, dialog.querySelector(".form p").textContent] };
        """,
    )
    assert shown["keys"] == [
        "ui.export.results.written",
        "ui.export.results.written_anomaly",
        "ui.export.results.written_objects",
        "ui.export.results.written_objects",
    ]
    title, written, intro = shown["shown"]
    assert title == "ui.export.results.title" and intro == "ui.export.results.intro"
    assert "ui.export.results.written" in written and "ui.export.results.kept" in written
    for language in ("pt", "en"):
        words = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8"))
        assert "results_coco.json" in words["ui.export.results.written_objects"]
        assert "{name}" in words["ui.export.results.intro"]


def test_the_export_menu_and_card_offer_the_results():
    menus = read_static("js", "components", "data", "data-menus.js")
    assert "openResultsDialog" in menus and "ui.export.menu.results" in menus
    card = read_static("js", "components", "export-card.js")
    assert "ui.export.card.format.results" in card and "ui.export.card.without_answer" in card
