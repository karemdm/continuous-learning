# ruff: noqa: E501 (lines of JavaScript)
import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

from continuous_learning.web.pages import STATIC_DIR

MODULE = ("components", "data", "data-menus.js")

PAGE = """
globalThis.addEventListener = () => {};
globalThis.removeEventListener = () => {};
// the stub reads double quotes only
const findAll = Element.prototype.querySelectorAll;
Element.prototype.querySelectorAll = function (selector) { return findAll.call(this,
  selector.replaceAll("'", '"')); };
const root = document.createElement("div");
const holder = (attr) => {
  const node = document.createElement("div");
  node.setAttribute(attr, "");
  root.append(node);
  return node;
};
const imports = holder("data-import-menu");
const exportsHolder = holder("data-export-menu");
const empty = document.createElement("div");
empty.id = "data-empty";
const hint = document.createElement("p");
hint.setAttribute("data-i18n", "ui.data.empty.labeled");
empty.append(hint);
const input = document.createElement("input");
input.id = "file-input";
const labeled = document.createElement("button");
labeled.setAttribute("data-import", "labeled");
const caption = document.createElement("span");
caption.setAttribute("data-i18n", "ui.labeled.entry");
labeled.append(caption);
root.append(empty, input, labeled);
const make = (type) => ({
  root, q: (selector) => (selector.includes("^=") ? hint : root.querySelector(selector)),
    project: { id: "p1", type }, tasks: [], session: null,
  importButtons: [labeled], signal: new AbortController().signal, fileInput: null, grid: null,
});
const items = (holderNode) => holderNode.querySelectorAll("[role='menuitem']");
"""


@needs_node
def test_the_empty_data_hint_names_the_import_button_of_the_type():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const out = {};
        for (const type of ["classification", "detection", "segmentation"]) {
          const s = make(type);
          mod.wireImportButtons(s);
          out[type] = [hint.dataset.i18n, caption.dataset.i18n];
        }
        return out;
        """,
    )
    assert shown == {
        "classification": ["ui.data.empty.labeled", "ui.labeled.entry"],
        "detection": ["ui.data.empty.labeled_boxes", "ui.boximport.entry"],
        "segmentation": ["ui.data.empty.labeled_shapes", "ui.shapeimport.entry"],
    }
    for language in ("en", "pt"):
        texts = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8"))
        assert texts["ui.boximport.entry"] in texts["ui.data.empty.labeled_boxes"]
        assert texts["ui.shapeimport.entry"] in texts["ui.data.empty.labeled_shapes"]


@needs_node
def test_the_menus_offer_the_imports_and_the_exports_of_the_type_and_wait_during_an_import():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const s = make("detection");
        mod.paintMenus(s);
        const count = (node) => items(node).length;
        const first = [count(imports), count(exportsHolder)];
        const exportLabels = items(exportsHolder).map((item) => item.textContent);
        s.session = {};
        mod.paintMenus(s);
        const trigger = imports.querySelector(".menu > button");
        return { first, exportLabels, disabled: trigger.disabled };
        """,
    )
    assert shown["first"] == [4, 7]
    assert "ui.export.menu.voc" in shown["exportLabels"]
    assert "ui.export.menu.folders" not in shown["exportLabels"]
    assert shown["disabled"] is True


@needs_node
def test_the_palette_names_an_import_once_and_an_export_after_its_menu():
    hotkeys = json.dumps(STATIC_DIR.joinpath("js", "shell", "hotkeys.js").as_uri())
    shown = dom_run(
        MODULE,
        PAGE
        + f"const keys = await import({hotkeys});"
        + """
        const s = make("classification");
        mod.registerDataActions(s);
        return keys.listCommands().map((item) => item.title).filter((title) => title.includes("ui."));
        """,
    )
    imports = [title for title in shown if "export" not in title]
    assert imports == [
        "ui.data.choose_files",
        "ui.data.import_folder",
        "ui.data.import_video",
        "ui.labeled.entry",
    ]
    assert all(title.startswith("ui.export.menu: ") for title in shown if title not in imports)


@needs_node
def test_the_yolo_export_of_polygons_is_named_as_the_import_names_it():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const labels = {};
        for (const type of ["detection", "segmentation"]) {
          mod.paintMenus(make(type));
          labels[type] = items(exportsHolder).map((item) => item.textContent);
        }
        return labels;
        """,
    )
    assert "ui.export.menu.yolo" in shown["detection"] and "ui.export.menu.yolo_seg" not in shown["detection"]
    assert (
        "ui.export.menu.yolo_seg" in shown["segmentation"]
        and "ui.export.menu.yolo" not in shown["segmentation"]
    )


@needs_node
def test_an_export_item_opens_the_dialog_with_the_images_selected_in_the_grid():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        globalThis.fetch = async () => ({ status: 200, ok: true, headers: { get: () => null }, json: async () => ({}) });
        const s = make("classification");
        s.grid = { selectedIds: () => ["a", "b"] };
        mod.paintMenus(s);
        items(exportsHolder).find((item) => item.textContent === "ui.export.menu.folders").click();
        await tick();
        const radio = document.querySelector("#export-scope-selected");
        return { found: radio !== null, off: radio?.disabled, on: radio?.checked };
        """,
    )
    assert shown == {"found": True, "off": False, "on": True}


@needs_node
def test_a_project_of_boxes_with_a_video_offers_the_formats_of_its_tracks_in_export_and_the_palette():
    hotkeys = json.dumps(STATIC_DIR.joinpath("js", "shell", "hotkeys.js").as_uri())
    shown = dom_run(
        MODULE,
        PAGE
        + f"const keys = await import({hotkeys});"
        + """
        let videos = [];
        globalThis.fetch = async (url) => ({ status: 200, ok: true, headers: { get: () => null },
          json: async () => (String(url).endsWith("/videos") ? { videos } : {}) });
        const labels = () => items(exportsHolder).map((item) => item.textContent);
        const palette = () => keys.listCommands().map((item) => item.title).filter((title) => title.includes("ui.export.menu."));
        const s = make("detection");
        mod.registerDataActions(s);
        mod.paintMenus(s);
        await mod.readVideos(s);
        const without = [labels(), palette().length];
        videos = [{ id: "v", name: "rua", frames: 3 }];
        await mod.readVideos(s);
        const menu = labels();
        const shapes = make("segmentation");
        shapes.videos = videos;
        mod.paintMenus(shapes);
        return { without, menu, palette: palette(), shapes: labels() };
        """,
    )
    assert "ui.export.menu.mot" not in shown["without"][0] and shown["without"][1] == 7
    # after the formats for images
    assert shown["menu"][5:7] == ["ui.export.menu.mot", "ui.export.menu.cvat_video"]
    assert "ui.export.menu: ui.export.menu.mot" in shown["palette"] and len(shown["palette"]) == 9
    assert "ui.export.menu.mot" not in shown["shapes"]  # the tracks of a video are boxes
