# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "folder-dialog.js")

PAGE = """
const requests = [];
let reply = { ok: true, status: 200, data: { id: "job1" } };
globalThis.fetch = async (url, init = {}) => {
  requests.push({ url: String(url), body: init.body ? JSON.parse(init.body) : null });
  return { ok: reply.ok, status: reply.status, json: async () => reply.data, headers: new Headers() };
};
const open = (tasks = [], offerMasks = true, openLabeled = null) => {
  const started = [];
  mod.folderDialog("p1", tasks, (job) => started.push(job), offerMasks, openLabeled);
  return started;
};
const field = () => document.querySelector("#folder-path");
const press = async () => {
  const start = document.querySelectorAll(".dialog-foot button").at(-1);
  start.click();
  await tick(); await tick(); await tick();
};
"""


@needs_node
def test_the_path_can_be_browsed_for_a_folder_but_not_made_there():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        reply = { ok: true, status: 200, data: { path: "/data", parent: "/", home: "/h", drives: [], truncated: false, entries: [] } };
        open();
        field().value = "/data";
        document.querySelector("#folder-picker-browse").click();
        await tick();
        return [requests.at(-1).url, document.querySelector("#folder-picker-new").hidden];
        """,
    )
    assert shown == ["/api/browse?path=%2Fdata&drives=false&files=images", True]


@needs_node
def test_an_empty_path_is_refused_without_calling_the_server():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        open();
        await press();
        return { requests: requests.length, error: document.querySelector("#folder-error").textContent,
          invalid: field().getAttribute("aria-invalid"), open: document.querySelector("dialog") !== null };
        """,
    )
    assert shown == {"requests": 0, "error": "ui.data.folder.empty", "invalid": "true", "open": True}


@needs_node
def test_a_path_is_sent_with_the_task_fields_and_the_choices_are_remembered():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const started = open([{ name: "Task 2" }]);
        field().value = "  /data/photos ";
        document.querySelector("#folder-masks").checked = false;
        document.querySelector("#folder-task-name").value = "Weekend";
        await press();
        await new Promise((done) => setTimeout(done, 5));
        return { sent: requests[0], started, saved: localStorage.getItem("cl.import_folder:p1"),
          masks: localStorage.getItem("cl.import_folder_masks"), closed: document.querySelector("dialog") === null };
        """,
    )
    assert shown["sent"]["url"] == "/api/projects/p1/images/import-folder"
    body = shown["sent"]["body"]
    assert body["path"] == "/data/photos" and body["detect_masks"] is False
    assert body["task_name"] == "Weekend" and body["confirmed"] is False
    assert shown["started"] == [{"id": "job1"}] and shown["closed"] is True
    assert shown["saved"] == "/data/photos" and shown["masks"] == "off"


@needs_node
def test_the_folder_typed_in_one_project_is_not_offered_in_another():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        localStorage.setItem("cl.import_folder:p1", "/data/flowers");
        mod.folderDialog("p2", [], () => {});
        const other = field().value;
        document.querySelectorAll("dialog").forEach((dialog) => dialog.remove());
        open();
        return [other, field().value];
        """,
    )
    assert shown == ["", "/data/flowers"]


@needs_node
def test_a_project_without_masks_never_asks_for_them_and_keeps_them_apart_as_the_cli_does():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        open([], false);
        field().value = "/x";
        await press();
        return { box: document.querySelector("#folder-masks"), sent: requests[0].body.detect_masks };
        """,
    )
    assert shown == {"box": None, "sent": True}  # a mask beside its photo is never imported as an image


@needs_node
def test_a_refused_path_is_written_under_the_field_and_the_dialog_stays_open():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        reply = { ok: false, status: 400, data: { code: "folder_not_found", detail: "No such folder" } };
        const started = open();
        field().value = "/nowhere";
        await press();
        return { error: document.querySelector("#folder-error").textContent, started,
          invalid: field().getAttribute("aria-invalid"), open: document.querySelector("dialog") !== null,
          saved: localStorage.getItem("cl.import_folder:p1") };
        """,
    )
    assert shown == {"error": "No such folder", "started": [], "invalid": "true", "open": True, "saved": None}


@needs_node
def test_the_message_about_a_refused_path_goes_away_on_the_first_edit_of_the_field():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        reply = { ok: false, status: 400, data: { code: "folder_not_found", detail: "No such folder" } };
        open();
        field().value = "/nowhere";
        await press();
        field().value = "/somewhere";
        field().dispatchEvent(new Event("input"));
        return { error: document.querySelector("#folder-error").textContent, invalid: field().getAttribute("aria-invalid") };
        """,
    )
    assert shown == {"error": "", "invalid": None}


@needs_node
def test_the_dialog_says_the_folder_is_being_read_while_the_server_answers_and_clears_it_when_refused():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        let release = () => undefined;
        globalThis.fetch = () => new Promise((done) => { release = () => done({ ok: false, status: 400, json: async () => ({ code: "folder_not_found", detail: "No such folder" }), headers: new Headers() }); });
        open();
        field().value = "/big";
        await press();
        const waiting = document.querySelector("#folder-reading").textContent;
        release();
        await tick(); await tick(); await tick();
        return [waiting, document.querySelector("#folder-reading").textContent];
        """,
    )
    assert shown == ["ui.data.folder.reading", ""]


@needs_node
def test_a_system_folder_warning_is_confirmed_by_pressing_again():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        reply = { ok: false, status: 409, data: { code: "folder_is_system", detail: "A system folder" } };
        open();
        field().value = "/usr";
        await press();
        reply = { ok: true, status: 200, data: { id: "j2" } };
        await press();
        return requests.map((r) => r.body.confirmed);
        """,
    )
    assert shown == [False, True]


@needs_node
def test_the_labeled_hint_appears_only_when_a_labeled_import_can_be_opened():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        open([], true, null);
        const without = document.querySelector("#folder-labeled-hint");
        document.querySelector("dialog").remove();
        open([], true, () => {});
        return { without, withHint: document.querySelector("#folder-labeled-hint") !== null };
        """,
    )
    assert shown == {"without": None, "withHint": True}


@needs_node
def test_the_help_is_one_line_under_the_field_that_names_browse_and_the_image_files():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        open();
        return { help: document.querySelector("#folder-help").textContent, folded: document.querySelector("details") };
        """,
    )
    assert shown == {"help": "ui.data.folder.help ui.data.folder.files", "folded": None}
