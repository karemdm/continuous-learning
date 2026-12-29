# ruff: noqa: E501 (lines of JavaScript)
import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import STATIC_DIR, needs_node

MODULE = ("components", "labeled-dialog.js")
EXPORT_URL = json.dumps(STATIC_DIR.joinpath("js", "components", "export-dialog.js").as_uri())

# the server refuses every source and every export, so the dialogs stay open with what they sent
SERVER = """
const sent = [];
globalThis.fetch = async (url, init = {}) => {
  if (init.method === "POST") sent.push(JSON.parse(init.body));
  const refused = init.method === "POST";
  return { ok: !refused, status: refused ? 400 : 200, json: async () => (refused ? { code: "invalid_request", params: {} } : {}), headers: new Headers() };
};
const settle = async () => { for (let i = 0; i < 10; i += 1) await tick(); };
const primary = () => document.querySelector("dialog .dialog-foot .btn-primary");
const close = () => document.querySelectorAll("dialog").forEach((dialog) => dialog.remove());
"""


@needs_node
def test_a_project_without_segmentation_is_not_asked_about_masks_when_it_imports_labels():
    """Classification alone has no mask option in the labeled import."""
    shown = dom_run(
        MODULE,
        SERVER
        + """
        const ask = async (project) => {
          mod.openLabeledImport(project, () => {});
          const row = document.querySelector("label[for=labeled-masks]");
          document.querySelector("#labeled-path").value = "/data/set";
          primary().click();
          await settle();
          close();
          return [row.hidden, sent.at(-1).detect_masks];
        };
        return [await ask({ id: "p1", type: "classification" }), await ask({ id: "p2", type: "anomaly" })];
        """,
    )
    assert shown == [[True, True], [False, True]]  # not asked: the masks stay apart all the same


@needs_node
def test_a_project_without_segmentation_exports_no_masks():
    """The class folders export of classification has no mask option."""
    shown = dom_run(
        MODULE,
        SERVER
        + f"""
        const exports = await import({EXPORT_URL});
        """
        + """
        const ask = async (project) => {
          exports.openExportDialog({ project, onStarted() {} });
          const masks = document.querySelector("#export-masks");
          masks.checked = true;
          document.querySelector("#export-folder").value = "/out";
          primary().click();
          await settle();
          close();
          return [masks.closest("label").hidden, sent.at(-1).masks];
        };
        return [await ask({ id: "p1", type: "classification" }), await ask({ id: "p2", type: "anomaly" })];
        """,
    )
    assert shown == [[True, False], [False, True]]


@needs_node
def test_the_browse_list_of_the_labeled_import_follows_the_kind_of_source():
    shown = dom_run(
        MODULE,
        SERVER
        + """
        const urls = [];
        globalThis.fetch = async (url) => {
          urls.push(String(url));
          return { ok: true, status: 200, headers: new Headers(), json: async () => ({ path: "/x", parent: null, home: "/h", drives: [], truncated: false, entries: [] }) };
        };
        mod.openLabeledImport({ id: "p1", type: "classification" }, () => {});
        const path = document.querySelector("#labeled-path");
        path.value = "/data";
        document.querySelector("#labeled-picker-browse").click();
        await tick();
        const csv = document.querySelector("#labeled-kind-csv");
        csv.checked = true;
        csv.dispatchEvent(new Event("change", { bubbles: true }));
        path.value = "/data/labels.csv";
        document.querySelector("#labeled-picker-browse").click();
        await tick();
        return urls.filter((url) => !url.includes("places"));
        """,
    )
    assert shown == [
        "/api/browse?path=%2Fdata&drives=false&files=images",
        "/api/browse?path=%2Fdata&drives=false&files=csv",
    ]


@needs_node
def test_the_remembered_path_of_the_labeled_import_is_selected_so_typing_replaces_it():
    shown = dom_run(
        MODULE,
        SERVER
        + """
        let selected = 0;
        const proto = Object.getPrototypeOf(document.createElement("input"));
        proto.select = function select() { if (this.id === "labeled-path") selected += 1; };
        mod.openLabeledImport({ id: "p1", type: "classification" }, () => {});
        return [selected];
        """,
    )
    assert shown == [1]


@needs_node
def test_the_source_typed_in_one_project_is_not_offered_in_another():
    shown = dom_run(
        MODULE,
        SERVER
        + """
        localStorage.setItem("cl.labeled_folder:p1", "/data/flowers");
        mod.openLabeledImport({ id: "p2", type: "anomaly" }, () => {});
        const other = document.querySelector("#labeled-path").value;
        close();
        mod.openLabeledImport({ id: "p1", type: "classification" }, () => {});
        return [other, document.querySelector("#labeled-path").value];
        """,
    )
    assert shown == ["", "/data/flowers"]
