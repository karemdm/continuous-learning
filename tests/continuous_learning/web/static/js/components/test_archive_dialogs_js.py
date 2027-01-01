# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "archive-dialogs.js")

SERVER = """
const requests = [];
let refuse = null;
const versions = [{ version: 2, name: "", family: "yolo", licences: ["AGPL-3.0"], research_only: true }];
let found = { count: 2 };
globalThis.fetch = async (url, init = {}) => {
  const path = String(url);
  requests.push({ path, method: init.method ?? "GET", body: init.body ? JSON.parse(init.body) : null });
  if (refuse && init.method === "POST") {
    const code = refuse;
    refuse = null;
    return { ok: false, status: 400, json: async () => ({ code }), headers: new Headers() };
  }
  const data = path.endsWith("/archive/weights") ? { versions } : path.endsWith("/archive/videos") ? found : { id: "j1", entries: [], drives: [], path: "" };
  return { ok: true, status: 200, json: async () => data, headers: new Headers() };
};
const press = async () => { document.querySelector("dialog .dialog-foot .btn-primary").click(); await tick(); await tick(); };
"""


@needs_node
def test_the_export_dialog_leaves_the_boxes_off_and_lists_the_licences_once_the_box_is_ticked():
    shown = dom_run(
        MODULE,
        SERVER
        + """
        mod.openArchiveExportDialog({ id: "p1", name: "Cats" }, () => {});
        await tick();
        const images = document.querySelector("#archive-images");
        const weights = document.querySelector("#archive-weights");
        const videos = document.querySelector("#archive-videos");
        const box = document.querySelector(".archive-licences-box");
        const before = { images: images.checked, weights: weights.checked, videos: videos.checked, hidden: box.hidden };
        weights.checked = true;
        weights.dispatchEvent(new Event("change"));
        const items = box.querySelectorAll("li").map((item) => item.textContent);
        return { before, hidden: box.hidden, items, asked: requests.map((r) => r.path) };
        """,
    )
    assert shown["before"] == {"images": False, "weights": False, "videos": False, "hidden": True}
    assert shown["hidden"] is False
    assert shown["items"] == ["ui.archive.licence_lineui.archive.research_only"]
    assert shown["asked"] == ["/api/projects/p1/archive/weights", "/api/projects/p1/archive/videos"]


@needs_node
def test_the_videos_box_says_how_many_videos_it_adds_and_is_off_for_a_project_without_videos():
    shown = dom_run(
        MODULE,
        SERVER
        + """
        const read = () => {
          const box = document.querySelector("#archive-videos");
          return { disabled: box.disabled, help: document.querySelector("#archive-videos-help").textContent };
        };
        mod.openArchiveExportDialog({ id: "p1", name: "Cats" }, () => {});
        await tick();
        const some = read();
        found = { count: 0 };
        mod.openArchiveExportDialog({ id: "p1", name: "Cats" }, () => {});
        await tick();
        return { some, none: read() };
        """,
    )
    assert shown["some"] == {"disabled": False, "help": "ui.archive.videos_help ui.archive.videos_count"}
    assert shown["none"] == {"disabled": True, "help": "ui.archive.videos_none"}


@needs_node
def test_the_export_sends_the_boxes_and_repeats_the_warning_about_a_system_folder_as_confirmed():
    shown = dom_run(
        MODULE,
        SERVER
        + """
        let started = null;
        mod.openArchiveExportDialog({ id: "p1", name: "Cats" }, (job) => { started = job; });
        await tick();
        document.querySelector("#archive-folder").value = "C:/Windows";
        document.querySelector("#archive-images").checked = true;
        document.querySelector("#archive-videos").checked = true;
        refuse = "folder_is_system";
        await press();
        const open = document.querySelector("dialog").open;
        await press();
        await new Promise((done) => setTimeout(done, 5));
        return { open, posts: requests.filter((r) => r.method === "POST").map((r) => [r.path, r.body]),
          started, stored: localStorage.getItem("cl.archive_folder") };
        """,
    )
    assert shown["open"] is True
    body = {"folder": "C:/Windows", "images": True, "weights": False, "videos": True}
    assert shown["posts"] == [
        ["/api/projects/p1/archive", {**body, "confirmed": False}],
        ["/api/projects/p1/archive", {**body, "confirmed": True}],
    ]
    assert shown["started"] == {"id": "j1", "entries": [], "drives": [], "path": ""}
    assert shown["stored"] == "C:/Windows"


@needs_node
def test_only_the_folder_picker_of_the_archive_can_make_a_folder():
    shown = dom_run(
        MODULE,
        SERVER
        + """
        mod.openArchiveExportDialog({ id: "p1", name: "Cats" }, () => {});
        document.querySelector("#archive-folder-picker-browse").click();
        const exporting = document.querySelector("#archive-folder-picker-new").hidden;
        mod.openArchiveImportDialog(() => {});
        document.querySelector("#archive-file-picker-browse").click();
        return [exporting, document.querySelector("#archive-file-picker-new").hidden];
        """,
    )
    assert shown == [False, True]


@needs_node
def test_the_pickers_choose_a_folder_to_export_and_a_zip_file_to_import():
    shown = dom_run(
        MODULE,
        SERVER
        + """
        mod.openArchiveExportDialog({ id: "p1", name: "Cats" }, () => {});
        const escape = (id) => document.querySelector(id).dispatchEvent(Object.assign(new Event("keydown", { cancelable: true }), { key: "Escape" }));
        document.querySelector("#archive-folder-picker-browse").click();
        await tick();
        escape("#archive-folder-picker-dialog");
        mod.openArchiveImportDialog(() => {});
        document.querySelector("#archive-file").value = "C:/a/b.zip";
        document.querySelector("#archive-file-picker-browse").click();
        await tick();
        escape("#archive-file-picker-dialog");
        await press();
        return requests.map((r) => [r.path, r.body]);
        """,
    )
    browses = [path for path, _ in shown if path.startswith("/api/browse?")]
    assert "files=" not in browses[0] and "files=zip" in browses[1]
    assert ["/api/archives/import", {"path": "C:/a/b.zip"}] in shown
