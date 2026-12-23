from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "version-data.js")

SETUP = """
const calls = [];
const routes = {};
globalThis.fetch = async (path, init = {}) => {
  const method = init.method ?? "GET";
  calls.push({ method, path, body: init.body ? JSON.parse(init.body) : null });
  const hit = routes[`${method} ${path}`];
  const out = typeof hit === "function" ? hit() : hit;
  return {
    status: out?.status ?? 200,
    ok: (out?.status ?? 200) < 400,
    headers: { get: () => null },
    json: async () => out?.data ?? out ?? {},
  };
};
const toasts = document.createElement("div");
toasts.id = "toasts";
document.body.append(toasts);
const toastTexts = () => toasts.children.map((toast) => toast.textContent);
const settle = async () => { for (let i = 0; i < 6; i += 1) { await tick(); } };
const dialogOf = () => document.body.querySelector("dialog");
const press = (selector) => dialogOf().querySelector(selector).click();
const ctx = () => ({ project: { id: "p1", type: "detection" }, base: "/api/projects/p1/types/detection",
  signal: new AbortController().signal });
const folder = () => dialogOf().querySelector("#version-data-folder");
const start = () => press(".dialog-foot .btn-primary");
const EXPORT = "POST /api/projects/p1/types/detection/models/3/export-data";
"""


@needs_node
def test_the_sentence_of_a_finished_export_names_the_folder_and_the_train_and_test_counts():
    code = (
        SETUP
        + """
        return [
          mod.versionDataText(3, { result: { counts: { train: 8, test: 2 }, folder: "D:/out" } }),
          mod.versionDataText(3, { params: { folder: "E:/x" } }),
        ];
        """
    )
    first, second = dom_run(MODULE, code)
    assert first == "ui.versiondata.done" and second == "ui.versiondata.done"


@needs_node
def test_the_dialog_lists_what_goes_where_and_offers_the_format_and_the_folder():
    code = (
        SETUP
        + """
        mod.openVersionData(ctx(), 3);
        return {
          title: dialogOf().querySelector(".dialog-title").textContent,
          facts: dialogOf().querySelectorAll(".learn-consent-facts li").length,
          formats: dialogOf().querySelectorAll(".segmented button").length,
          folder: folder() !== null,
        };
        """
    )
    assert dom_run(MODULE, code) == {
        "title": "ui.versiondata.title",
        "facts": 3,
        "formats": 2,
        "folder": True,
    }


@needs_node
def test_starting_with_an_empty_folder_keeps_the_dialog_open_and_sends_nothing():
    code = (
        SETUP
        + """
        mod.openVersionData(ctx(), 3);
        folder().value = "";
        start();
        await settle();
        const error = dialogOf().querySelector("#version-data-folder-error").textContent;
        return [dialogOf() !== null, calls.length, error];
        """
    )
    assert dom_run(MODULE, code) == [True, 0, "ui.export.folder.empty"]


@needs_node
def test_a_started_export_closes_the_dialog_follows_the_job_and_reports_the_folder_and_counts():
    code = (
        SETUP
        + """
        routes[EXPORT] = { id: "j1" };
        routes["GET /api/jobs/j1"] = { id: "j1", state: "done", result: { counts: { train: 4, test: 1 },
          folder: "D:/out" } };
        mod.openVersionData(ctx(), 3);
        folder().value = "D:/out";
        start();
        await settle();
        await settle();
        return { call: calls[0], open: dialogOf() !== null, toasts: toastTexts(),
          format: localStorage.getItem("cl.training_set_format") };
        """
    )
    result = dom_run(MODULE, code)
    assert result["call"]["body"] == {"format": "coco", "folder": "D:/out", "confirmed": False}
    assert result["open"] is False and result["format"] == "coco"
    assert any("ui.versiondata.working" in text for text in result["toasts"])
    assert any("ui.versiondata.done" in text for text in result["toasts"])


@needs_node
def test_a_failed_job_shows_its_error_and_a_cancelled_one_says_it_was_cancelled():
    code = (
        SETUP
        + """
        const outcomes = [];
        for (const job of [{ state: "failed", error_code: "boom" }, { state: "cancelled" }]) {
          toasts.replaceChildren();
          routes[EXPORT] = { id: "j1" };
          routes["GET /api/jobs/j1"] = { id: "j1", ...job };
          mod.openVersionData(ctx(), 3);
          folder().value = "D:/out";
          start();
          await settle();
          await settle();
          outcomes.push(toastTexts().at(-1));
        }
        return outcomes;
        """
    )
    failed, cancelled = dom_run(MODULE, code)
    assert "ui.toast.error" in failed and "error.unknown" in failed
    assert "ui.models.export.cancelled" in cancelled


@needs_node
def test_after_a_reload_an_export_of_the_data_of_a_version_still_running_is_followed_to_its_message():
    code = (
        SETUP
        + """
        const result = { counts: { train: 4, test: 1 }, folder: "D:/out" };
        routes["GET /api/jobs/j7"] = { id: "j7", state: "done", result };
        const job = (id, kind, params, state = "running") => ({ id, kind, state, params });
        mod.resumeVersionData(ctx(), [
          job("j7", "export_dataset", { version: 3, type: "detection", layout: "training_set" }),
          job("j8", "export_dataset", { type: "detection", layout: "coco" }),
          job("j9", "export_dataset", { version: 2, type: "segmentation" }),
          job("j10", "export_dataset", { version: 1, type: "detection" }, "done"),
        ]);
        await settle();
        await settle();
        return { polled: calls.map((call) => call.path), toasts: toastTexts() };
        """
    )
    result = dom_run(MODULE, code)
    assert result["polled"] and all(path.startswith("/api/jobs/j7") for path in result["polled"])
    assert any("ui.versiondata.done" in text for text in result["toasts"])


@needs_node
def test_a_page_made_again_while_the_export_runs_does_not_say_the_same_thing_twice():
    code = (
        SETUP
        + """
        const result = { counts: { train: 4, test: 1 }, folder: "D:/out" };
        routes["GET /api/jobs/j7"] = { id: "j7", state: "done", result };
        const params = { version: 3, type: "detection" };
        const running = [{ id: "j7", kind: "export_dataset", state: "running", params }];
        mod.resumeVersionData(ctx(), running);
        mod.resumeVersionData(ctx(), running);
        await settle();
        await settle();
        return toastTexts();
        """
    )
    texts = dom_run(MODULE, code)
    assert [text for text in texts if "ui.versiondata.working" in text] == texts[:1]
    assert len([text for text in texts if "ui.versiondata.done" in text]) == 1
