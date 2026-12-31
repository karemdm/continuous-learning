# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

from continuous_learning.core.errors import texts

MODULE = ("components", "run-clear.js")


@needs_node
def test_the_runs_of_deleted_versions_are_removed_only_after_the_confirmation():
    shown = dom_run(
        MODULE,
        """
        const requests = [];
        globalThis.fetch = async (url, init = {}) => {
          requests.push([init.method ?? "GET", String(url)]);
          return { ok: true, status: 200, headers: new Headers(), json: async () => ({ removed: 1 }) };
        };
        const runs = [{ model: 2, model_exists: false }, { model: 1, model_exists: true }, { model: null }];
        let done = 0;
        const none = mod.clearDeletedButton("/api/projects/p1/types/classification", runs.slice(1), () => {});
        const button = mod.clearDeletedButton("/api/projects/p1/types/classification", runs, () => { done += 1; });
        button.click();
        const dialog = document.querySelector("dialog");
        const asked = [requests.length, dialog.querySelector(".dialog-foot .btn-danger").textContent];
        dialog.querySelector(".dialog-foot .btn-danger").click();
        await new Promise((resolve) => setTimeout(resolve, 0));
        return { none, text: button.textContent, gone: runs.map(mod.versionGone), asked, requests, done };
        """,
    )
    assert shown["none"] is None and shown["text"] == "ui.models.runs.clear_deleted"
    assert shown["gone"] == [True, False, False]
    assert shown["asked"] == [0, "ui.models.runs.clear_deleted_confirm"]
    assert shown["requests"] == [["DELETE", "/api/projects/p1/types/classification/runs/deleted"]]
    assert shown["done"] == 1
    for language in ("en", "pt"):
        assert "{count}" in texts(language)["ui.models.runs.clear_deleted_what.one"]


@needs_node
def test_a_stopped_run_is_deleted_from_its_card_or_with_all_the_others_after_saying_what_goes():
    shown = dom_run(
        MODULE,
        """
        const requests = [];
        globalThis.fetch = async (url, init = {}) => {
          requests.push([init.method ?? "GET", String(url)]);
          return { ok: true, status: 200, headers: new Headers(), json: async () => ({ removed: 1, freed: 0 }) };
        };
        const base = "/api/projects/p1/types/classification";
        const runs = [{ job: "j0003", state: "cancelled" }, { job: "j0002", state: "failed" }, { job: "j0001", state: "done", model: 1 }];
        let done = 0;
        const none = [mod.deleteRunButton(base, runs[2], "#1", () => {}), mod.deleteStoppedButton(base, runs.slice(2), () => {})];
        const one = mod.deleteRunButton(base, runs[0], "#3", () => { done += 1; });
        one.click();
        const dialog = document.querySelector("dialog");
        const said = [...dialog.querySelectorAll(".dialog-body p, p")].map((p) => p.textContent).filter(Boolean);
        const asked = requests.length;
        dialog.querySelector(".dialog-foot .btn-danger").click();
        await new Promise((resolve) => setTimeout(resolve, 0));
        const all = mod.deleteStoppedButton(base, runs, () => { done += 1; });
        all.click();
        document.querySelector("dialog .dialog-foot .btn-danger").click();
        await new Promise((resolve) => setTimeout(resolve, 0));
        return { none, said, asked, requests, done, all: all.textContent, stopped: runs.map(mod.isStopped) };
        """,
    )
    assert shown["none"] == [None, None] and shown["stopped"] == [True, True, False]
    assert shown["asked"] == 0 and "ui.models.runs.delete_goes" in shown["said"]
    assert "ui.models.runs.delete_stays" in shown["said"]
    assert shown["all"] == "ui.models.runs.delete_stopped"
    base = "/api/projects/p1/types/classification/runs"
    assert shown["requests"] == [["DELETE", f"{base}/j0003"], ["DELETE", f"{base}/stopped"]]
    assert shown["done"] == 2
    for language in ("en", "pt"):
        assert "{count}" in texts(language)["ui.models.runs.delete_stopped_goes.other"]


@needs_node
def test_cancel_stops_the_learning_then_deletes_its_run_and_says_when_it_ended_another_way():
    shown = dom_run(
        MODULE,
        """
        const requests = [];
        let ended = "cancelled";
        globalThis.fetch = async (url, init = {}) => {
          requests.push([init.method ?? "GET", String(url)]);
          return { ok: true, status: 200, headers: new Headers(), json: async () => ({ state: ended, removed: 1 }) };
        };
        const base = "/api/projects/p1/types/anomaly";
        let done = 0;
        const confirm = async () => {
          document.querySelector("dialog .dialog-foot .btn-danger").click();
          await new Promise((resolve) => setTimeout(resolve, 20));
        };
        mod.askCancelLearning(base, "j1", () => { done += 1; });
        const said = document.querySelector("dialog").textContent;
        await confirm();
        const first = [...requests];
        requests.length = 0;
        ended = "done";
        mod.askCancelLearning(base, "j2", () => { done += 1; });
        await confirm();
        return { said, first, late: requests, done, error: document.querySelector("dialog .field-error").textContent };
        """,
    )
    assert "ui.models.run.cancel_goes" in shown["said"] and "ui.models.runs.delete_stays" in shown["said"]
    assert shown["first"] == [
        ["POST", "/api/jobs/j1/cancel"],
        ["GET", "/api/jobs/j1"],
        ["DELETE", "/api/projects/p1/types/anomaly/runs/j1"],
    ]
    assert shown["late"] == [
        ["POST", "/api/jobs/j2/cancel"],
        ["GET", "/api/jobs/j2"],
    ]  # a run that finished is kept
    assert shown["done"] == 1 and shown["error"] == "ui.models.run.cancel_late"
