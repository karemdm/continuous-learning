# ruff: noqa: E501 (lines of JavaScript)
import json
import re

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node, scripts

from continuous_learning.web.pages import STATIC_DIR

MODULE = ("components", "version-actions.js")
ENGLISH = json.loads((STATIC_DIR.parents[1] / "i18n" / "en.json").read_text(encoding="utf-8"))

# the English texts are loaded; the server answers what `routes` holds (a part of the path to [status, body])
SETUP = (
    """
Object.defineProperty(Element.prototype, "options", { get() { return this.querySelectorAll("option"); } });
globalThis.location = { hash: "" };
globalThis.addEventListener = () => {};
globalThis.removeEventListener = () => {};
const toasts = document.createElement("div");
toasts.setAttribute("id", "toasts");
document.body.append(toasts);
const english = JSON.parse((await import("node:fs")).readFileSync("""
    + json.dumps(str(STATIC_DIR.parents[1] / "i18n" / "en.json"))
    + """, "utf-8"));
const requests = [];
const routes = { "/api/i18n/": [200, english] };
globalThis.fetch = async (url, init = {}) => {
  const path = String(url);
  if (!path.startsWith("/api/i18n/")) requests.push([init.method ?? "GET", path, init.body ? JSON.parse(init.body) : null]);
  const found = Object.keys(routes).filter((part) => path.includes(part)).sort((a, b) => b.length - a.length)[0];
  const value = found === undefined ? [404, { code: "not_found" }] : routes[found];
  const [status, body] = typeof value === "function" ? value() : value;
  return { ok: status < 300, status, headers: new Headers(), json: async () => body };
};
await (await import("""
    + json.dumps(STATIC_DIR.joinpath("js", "shell", "i18n.js").as_uri())
    + """)).setLanguage("en", false);
const settle = async () => { for (let i = 0; i < 10; i += 1) await tick(); };
const ctx = { base: "/api/projects/p0001/types/detection", project: { id: "p0001", type: "detection" }, signal: new AbortController().signal, reload: async () => {} };
const sent = () => requests.filter(([method]) => method !== "GET");
const toastOf = () => { const toast = toasts.lastElementChild; return toast && [toast.className, toast.textContent]; };
const exportTo = async (folder) => {
  mod.openModelExport(ctx, 2);
  const dialog = document.querySelector("dialog");
  dialog.querySelector("#model-export-folder").value = folder;
  dialog.querySelector(".dialog-foot .btn-primary").click();
  await settle();
  return { dialog, open: dialog.open, status: dialog.querySelector("#model-export-status").textContent, error: dialog.querySelector("#model-export-error").textContent };
};
"""
)


@needs_node
def test_a_version_becomes_current_only_after_the_person_confirmed():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        routes["/current"] = [200, { job: null }];
        const ask = async (confirm) => {
          const answer = mod.confirmMakeCurrent({ number: 2, current: 1, answers: true });
          const dialog = document.querySelector("dialog");
          dialog.querySelector(confirm ? ".dialog-foot .btn-primary" : ".dialog-foot .btn-secondary").click();
          return answer;
        };
        const refused = await ask(false);
        const confirmed = await ask(true);
        const before = sent().length;
        await mod.makeCurrent(ctx, 2);
        return [refused, confirmed, before, sent().map(([method, path]) => `${method} ${path}`), toastOf()[1]];
        """,
    )
    assert shown[:3] == [False, True, 0]
    assert shown[3] == ["POST /api/projects/p0001/types/detection/models/2/current"]
    assert shown[4].endswith(ENGLISH["ui.models.current.done_none"].replace("{model}", "2"))


@needs_node
def test_a_version_with_no_suggestion_to_write_says_so_before_and_after():
    # every image nobody labeled is kept to measure: the job runs but no suggestion shows
    shown = dom_run(
        MODULE,
        SETUP
        + """
        routes["/current"] = [200, { job: { id: "j9", state: "queued" } }];
        routes["/api/jobs/j9"] = [200, { id: "j9", state: "done" }];
        const none = { suggested: { n: 0, likely: 0, uncertain: 0, dont_know: 0 } };
        const some = { suggested: { n: 3, likely: 1, uncertain: 1, dont_know: 1 } };
        const answer = mod.confirmMakeCurrent({ number: 2, current: null, answers: mod.writesSuggestions(none) });
        const facts = document.querySelector("dialog").textContent;
        document.querySelector("dialog .dialog-foot .btn-primary").click();
        await answer;
        await mod.makeCurrent(ctx, 2, false);
        return [mod.writesSuggestions(none), mod.writesSuggestions(some), mod.writesSuggestions(undefined), facts, toastOf()[1]];
        """,
    )
    assert shown[:3] == [False, True, False]
    assert ENGLISH["ui.models.current.writes_none"] in shown[3]
    assert shown[4].endswith(ENGLISH["ui.models.current.done_none"].replace("{model}", "2"))


def test_no_other_script_makes_a_version_current():
    # a search of every script: no runtime equivalent in Node
    js = STATIC_DIR / "js"
    writers = [
        path.relative_to(js).as_posix()
        for path, text in scripts()
        if re.search(r"/models/\$\{[^}]+\}/current[`\"']\s*,\s*\{\s*method: \"POST\"", text)
    ]
    assert writers == ["components/version-actions.js"]  # the one place that makes a version current
    for name in (
        "compare-panel.js",
        "compare-verdict.js",
        "learning-curve.js",
        "evaluate-measure.js",
        "train-panel.js",
    ):
        assert "makeCurrent" not in (js / "components" / name).read_text(encoding="utf-8"), name
    assert "makeCurrent" not in (js / "pages" / "evaluate.js").read_text(encoding="utf-8")


@needs_node
def test_the_model_export_folder_can_be_browsed_and_made_where_it_is_chosen():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        mod.openModelExport(ctx, 2);
        const dialog = document.querySelector("dialog");
        dialog.querySelector("#model-export-picker-browse").click();
        return [dialog.querySelector("#model-export-picker-browse") !== null, document.querySelector("#model-export-picker-new").hidden];
        """,
    )
    assert shown == [True, False]


@needs_node
def test_a_model_export_without_the_onnx_package_shows_the_server_message_under_the_field():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        routes["/export"] = [422, { code: "export_not_installed", params: { missing: "onnx" } }];
        const { dialog, error, status } = await exportTo("C:/out");
        const offer = dialog.querySelector("#model-export-install .install-extra .install-box button")?.textContent ?? null;
        return [error, status, dialog.open, toasts.children.length, sent(), offer];
        """,
    )
    error, status, still_open, toasts, sent, offer = shown
    assert offer == ENGLISH["ui.models.export.install_go"]  # the shared install box of the components
    assert error == ENGLISH["error.export_not_installed"].replace("{missing}", "onnx") and status == ""
    assert still_open is True and toasts == 0  # quiet: the message is under the field, not in a toast
    assert sent == [
        [
            "POST",
            "/api/projects/p0001/types/detection/models/2/export",
            {"folder": "C:/out", "confirmed": False},
        ]
    ]


@needs_node
def test_install_and_export_installs_the_onnx_component_then_exports_again():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        routes["/export"] = [409, { code: "export_not_installed", params: { missing: "onnx" } }];
        const { dialog } = await exportTo("C:/out");
        routes["/api/ml/install-extra"] = [202, { id: "j9" }];
        routes["/api/jobs/j9"] = [200, { id: "j9", state: "done" }];
        routes["/export"] = [200, { id: "j1" }];
        routes["/api/jobs/j1"] = [200, { id: "j1", state: "done", result: { folder: "C:/out/m2", check: "passed" } }];
        dialog.querySelector("#model-export-install button").click();
        await settle();
        await settle();
        return { sent: sent(), offer: Boolean(dialog.querySelector("#model-export-install")), open: dialog.open,
          toast: toastOf() };
        """,
    )
    install = ["POST", "/api/ml/install-extra", {"extra": "onnx", "consent": True}]
    assert shown["sent"][1] == install and shown["sent"][2][1].endswith("/models/2/export")
    assert shown["offer"] is False and shown["open"] is False
    assert ENGLISH["ui.models.export.done"].split("{folder}")[0].replace("{model}", "2") in shown["toast"][1]


def test_the_export_messages_name_what_is_missing_and_the_folder():
    # the text files: no runtime equivalent in Node
    for lang in ("en", "pt"):
        texts = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{lang}.json").read_text(encoding="utf-8"))
        text = texts["error.export_not_installed"]
        assert "pip" not in text  # the export window offers the install, never a command to run
        assert "{python}" not in text and "{missing}" in text
        assert "{folder}" in texts["ui.models.export.done"] and "model.onnx" in texts["ui.models.export.done"]
        assert "{model}" in texts["ui.models.export.working"]
        assert "ONNX Runtime" in texts["ui.models.export.not_checked"]
        assert "{model}" in texts["error.export_check_failed"]


@needs_node
def test_a_model_export_closes_its_dialog_at_start_and_messages_follow_the_job_to_the_folder():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const seen = [];
        routes["/export"] = [200, { id: "j1" }];
        const job = (check) => () => {
          seen.push([...toasts.children].map((toast) => toast.textContent));
          return [200, { id: "j1", state: "done", result: { folder: "C:/out/m2", check } }];
        };
        routes["/api/jobs/j1"] = job("passed");
        const passed = await exportTo("C:/out");
        const first = [passed.open, toastOf()];
        routes["/api/jobs/j1"] = job("skipped");
        await exportTo("C:/out");
        const skipped = toastOf();
        routes["/export"] = [200, { id: "j2" }];
        routes["/api/jobs/j2"] = [200, { id: "j2", state: "cancelled" }];
        await exportTo("C:/out");
        return { seen, first, skipped, cancelled: toastOf() };
        """,
    )
    done = ENGLISH["ui.models.export.done"].replace("{model}", "2").replace("{folder}", "C:/out/m2")
    assert shown["seen"][0] == [ENGLISH["ui.models.export.working"].replace("{model}", "2")]
    is_open, toast = shown["first"]
    assert is_open is False
    assert (
        toast[0] == "toast toast-ok toast-has-action toast-path"
        and f"{done} {ENGLISH['ui.models.export.checked']}" in toast[1]
    )
    # a file that was not checked: a warning
    assert (
        shown["skipped"][0] == "toast toast-warn toast-has-action toast-path"
        and ENGLISH["ui.models.export.not_checked"] in shown["skipped"][1]
    )
    assert shown["cancelled"][1] == ENGLISH["ui.models.export.cancelled"]


@needs_node
def test_the_onnx_folder_is_remembered_for_each_project_and_not_for_all_of_them():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        routes["/export"] = [200, { id: "j1" }];
        routes["/api/jobs/j1"] = [200, { id: "j1", state: "done", result: { folder: "C:/out/m2" } }];
        await exportTo("C:/one");
        const kept = localStorage.getItem("cl.model_export_folder:p0001");
        const open = (id) => {
          mod.openModelExport({ ...ctx, project: { id, type: "detection" } }, 2);
          return [...document.querySelectorAll("#model-export-folder")].at(-1).value;
        };
        return [kept, open("p0002")];
        """,
    )
    assert shown == ["C:/one", ""]  # the other project starts empty


@needs_node
def test_a_version_is_deleted_from_its_card_after_reading_what_goes():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const open = async (impact) => {
          routes["/impact"] = [200, { examples: 3, answers: 1, suggestions: 0, busy: null, ...impact }];
          await mod.deleteVersionDialog(ctx, 2);
          const dialog = document.querySelector("dialog");
          return [dialog.querySelector(".btn-danger"), dialog.querySelector(".field-error").textContent];
        };
        const [refused, why] = await open({ current: true });
        const [button] = await open({ current: false });
        routes["/models/2"] = [200, {}];
        button.click();
        await settle();
        const { drawVersionCard } = await import(new URL("./version-card.js", """
        + json.dumps(STATIC_DIR.joinpath("js", "components", "version-actions.js").as_uri())
        + """).href);
        const removed = [];
        const card = drawVersionCard({ number: 2, family: "f", type: "detection", approach: "finetune", created: "2026-01-01" },
          { families: [], classes: [], isCurrent: false, canCompare: true, view: { open: false }, actions: { remove: (number) => removed.push(number), makeCurrent() {}, compare() {} }, predicting: null });
        [...card.querySelectorAll(".card-actions button")].find((item) => item.textContent.includes(english["ui.models.delete.button"])).click();
        return { refused: [refused.disabled, why], sent: sent().map(([method, path]) => `${method} ${path}`), removed };
        """,
    )
    assert shown["refused"] == [
        True,
        ENGLISH["error.model_is_current"].replace("{model}", "2"),
    ]  # refused up front, in words
    assert shown["sent"] == ["DELETE /api/projects/p0001/types/detection/models/2"]
    assert shown["removed"] == [2]


@needs_node
def test_the_onnx_export_dialog_has_a_browse_button_as_the_other_folder_fields():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        mod.openModelExport(ctx, 2);
        const dialog = document.querySelector("dialog");
        return [dialog.querySelector("#model-export-picker-browse")?.textContent ?? null, dialog.querySelector("#model-export-picker-browse")?.getAttribute("aria-haspopup")];
        """,
    )
    assert shown[0] == ENGLISH["ui.browse.button"] and shown[1] == "dialog"


@needs_node
def test_after_a_reload_an_onnx_export_still_running_is_followed_to_its_message():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        routes["/api/jobs/j5"] = [200, { id: "j5", state: "done", result: { folder: "C:/out/m4", check: "passed" } }];
        const job = (id, params, state = "running", kind = "ml_export_model") => ({ id, kind, state, params });
        mod.resumeModelExports({ ...ctx, project: { id: "p0001", type: "detection" } }, [
          job("j5", { type: "detection", model: 4, folder: "C:/out/m4" }),
          job("j6", { type: "segmentation", model: 1 }),
          job("j7", { type: "detection", model: 2 }, "done"),
          job("j8", { type: "detection", version: 2 }, "running", "export_dataset"),
        ]);
        await settle();
        return { polled: [...new Set(requests.map(([, path]) => path))], toast: toastOf() };
        """,
    )
    assert shown["polled"] == ["/api/jobs/j5"]
    done = ENGLISH["ui.models.export.done"].replace("{model}", "4").replace("{folder}", "C:/out/m4")
    assert shown["toast"][0] == "toast toast-ok toast-has-action toast-path" and done in shown["toast"][1]


@needs_node
def test_pinning_the_version_that_already_suggests_says_it_keeps_suggesting():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        mod.confirmMakeCurrent({ number: 10, current: 10, answers: true });
        return document.querySelector("dialog").textContent;
        """,
    )
    assert ENGLISH["ui.models.current.from_same"].replace("{model}", "10") in shown
