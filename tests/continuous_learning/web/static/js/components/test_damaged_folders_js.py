from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "damaged-folders.js")

SETUP = """
const calls = [];
let respond = () => null;
globalThis.fetch = async (path, init = {}) => {
  calls.push({ path, method: init.method ?? "GET" });
  const out = respond(path, init);
  const status = out?.status ?? 204;
  return { status, ok: status < 400, headers: { get: () => null }, json: async () => out?.body ?? {} };
};
const region = document.createElement("div");
region.id = "toasts";
document.body.append(region);
const trashed = [];
const dialog = () => document.body.querySelector("dialog");
const item = (code) => mod.damagedItem({ id: "proj-1", code, file: "labels.json" }, () => trashed.push(true));
const row = (code = "damaged_file") => item(code);
"""


@needs_node
def test_the_row_names_the_folder_in_code_style_and_gives_the_reason_with_the_file():
    script = (
        SETUP
        + """
    const li = row("damaged_file");
    return { tag: li.localName, id: li.querySelector("code").textContent, text: li.textContent };
    """
    )
    found = dom_run(MODULE, script)
    assert found["tag"] == "li" and found["id"] == "proj-1"
    assert found["text"].startswith("proj-1: ui.projects.damaged.damaged_file")


@needs_node
def test_each_known_code_has_its_own_reason_and_any_other_code_falls_back_to_the_general_one():
    script = (
        SETUP
        + """
    const reason = (code) => row(code).querySelector("span").textContent;
    return [reason("damaged_file"), reason("unsupported_format_version"), reason("something_new")];
    """
    )
    assert dom_run(MODULE, script) == [
        "ui.projects.damaged.damaged_file",
        "ui.projects.damaged.unsupported_format_version",
        "ui.projects.damaged.other",
    ]


@needs_node
def test_the_trash_button_opens_a_confirmation_that_names_the_folder_and_changes_nothing_yet():
    script = (
        SETUP
        + """
    const li = row();
    li.querySelector("button").click();
    return {
      title: dialog().querySelector(".dialog-title").textContent,
      body: dialog().querySelector(".dialog-body p").textContent,
      calls: calls.length,
    };
    """
    )
    found = dom_run(MODULE, script)
    assert found == {
        "title": "ui.projects.damaged.trash_title",
        "body": "ui.projects.damaged.trash_body",
        "calls": 0,
    }


@needs_node
def test_confirming_moves_the_project_to_the_trash_and_refreshes_the_list_afterwards():
    script = (
        SETUP
        + """
    row().querySelector("button").click();
    dialog().querySelector(".btn-danger").click();
    await tick();
    await new Promise((resolve) => setTimeout(resolve, 10));
    return {
      calls, trashed, gone: dialog() === null,
      toast: region.querySelector(".toast").className,
    };
    """
    )
    found = dom_run(MODULE, script)
    assert found["calls"] == [{"path": "/api/projects/proj-1", "method": "DELETE"}]
    assert found["trashed"] == [True] and found["gone"] is True and found["toast"] == "toast toast-ok"


@needs_node
def test_a_refusal_keeps_the_dialog_open_and_writes_the_error_under_the_text():
    script = (
        SETUP
        + """
    respond = () => ({ status: 409, body: { code: "unknown", params: {},
      detail: "Locked by another process" } });
    row().querySelector("button").click();
    dialog().querySelector(".btn-danger").click();
    await tick();
    await tick();
    return {
      open: dialog() !== null, error: dialog().querySelector(".field-error").textContent,
      trashed, enabled: !dialog().querySelector(".btn-danger").disabled,
    };
    """
    )
    found = dom_run(MODULE, script)
    assert found == {"open": True, "error": "Locked by another process", "trashed": [], "enabled": True}
