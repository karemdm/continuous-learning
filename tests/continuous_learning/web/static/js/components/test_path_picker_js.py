# ruff: noqa: E501 (lines of JavaScript)
import json
import re

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node, read_static

from continuous_learning.web.pages import STATIC_DIR

MODULE = ("components", "path-picker.js")

PICKER = """
const requests = [];
const folder = (path) => ({ path, parent: "/home", home: "/home/me", drives: [], truncated: false,
  entries: [{ name: "sub", path: `${path}/sub`, kind: "folder" }, { name: "a.json", path: `${path}/a.json`, kind: "file" }] });
globalThis.fetch = async (url) => {
  requests.push(String(url));
  const path = new URL(String(url), "http://x").searchParams.get("path") || "/home/me";
  return { ok: true, status: 200, json: async () => folder(path), headers: new Headers() };
};
const input = document.createElement("input");
const typed = [];
input.addEventListener("input", () => typed.push(input.value));
const picker = mod.createPathPicker({ input, id: "p" });
document.body.append(picker.row, picker.panel);
const browse = picker.row.querySelector("#p-browse");
const entry = (name) => [...picker.panel.querySelectorAll(".picker-entry")].find((b) => b.textContent.includes(name));
"""


@needs_node
def test_browse_lists_the_typed_folder_the_field_follows_it_and_use_this_folder_closes_the_list():
    shown = dom_run(
        MODULE,
        PICKER
        + """
        input.value = "/data";
        browse.click();
        await tick();
        const opened = [picker.panel.hidden, browse.getAttribute("aria-expanded"), picker.panel.querySelector("#p-where").textContent];
        entry("sub").click();
        await tick();
        const browsing = [input.value, picker.panel.hidden];
        [...picker.panel.querySelectorAll("button")].find((b) => b.textContent === "ui.browse.use_folder").click();
        return { opened, browsing, requests, typed, closed: [picker.panel.hidden, browse.getAttribute("aria-expanded")], focused: document.activeElement === input };
        """,
    )
    assert shown["opened"] == [False, "true", "/data"]
    assert shown["requests"] == [
        "/api/browse?path=%2Fdata&drives=false",
        "/api/browse?path=%2Fdata%2Fsub&drives=false",
    ]
    assert shown["browsing"] == ["/data/sub", False]
    assert (
        shown["typed"] == ["/data/sub", "/data/sub"]
        and shown["closed"] == [True, "false"]
        and shown["focused"] is True
    )


@needs_node
def test_in_a_file_mode_the_picker_starts_at_the_folder_of_the_typed_file_and_a_click_on_a_file_chooses_it():
    shown = dom_run(
        MODULE,
        PICKER
        + """
        picker.setMode("json");
        input.value = "/data/old.json";
        browse.click();
        await tick();
        const use = [...picker.panel.querySelectorAll("button")].find((b) => b.textContent === "ui.browse.use_folder");
        const hidden = use.hidden;
        entry("a.json").click();
        return { requests, typed, hidden, closed: picker.panel.hidden };
        """,
    )
    assert shown["requests"] == ["/api/browse?path=%2Fdata%2F&drives=false&files=json"]
    assert shown["typed"] == ["/data//a.json"] and shown["hidden"] is True and shown["closed"] is True


def test_every_path_field_of_the_import_dialogs_has_the_browse_picker():
    for name in ("folder-dialog.js", "labeled-dialog.js", "boxes/boxes-dialog-source.js"):
        source = read_static("js", "components", *name.split("/"))
        assert "createPathPicker(" in source and ".panel" in source, name
    boxes = read_static("js", "components", "boxes", "boxes-dialog-source.js")
    picks = 'masks: "folder", voc: "folder", labelme: "folder" }'
    assert 'PICK_MODE = { coco: "json", cvat: "xml", yolo: "folder", ' + picks in boxes
    assert "picker.setMode(state.kind)" in read_static("js", "components", "labeled-dialog.js")


def test_the_picker_is_a_factory_with_one_state_object_and_no_nested_named_functions():
    picker = read_static("js", "components", "path-picker.js")
    assert "const s = {" in picker and "\n  function " not in picker and "\n    function " not in picker
    for language in ("en", "pt"):
        path = STATIC_DIR.parents[1] / "i18n" / f"{language}.json"
        words = json.loads(path.read_text(encoding="utf-8"))
        for key in re.findall(r'"(ui\.browse\.[a-z_]+)"', picker):
            assert key in words, (language, key)
