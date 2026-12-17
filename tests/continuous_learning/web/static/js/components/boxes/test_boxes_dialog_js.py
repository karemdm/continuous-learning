# ruff: noqa: E501 (lines of JavaScript)
import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import STATIC_DIR, needs_node

from continuous_learning.core.errors import texts

PREVIEW = ("components", "boxes", "boxes-dialog-preview.js")
SOURCE = ("components", "boxes", "boxes-dialog-source.js")
I18N_URL = json.dumps(STATIC_DIR.joinpath("js", "shell", "i18n.js").as_uri())
WORDS = json.dumps({key: value for key, value in texts("en").items() if key.startswith("ui.shapeimport.")})

SETUP = """
const calls = [];
globalThis.fetch = async (url, init) => {
  calls.push({ url, body: JSON.parse(init.body ?? "null") });
  return { ok: true, status: 200, json: async () => FOUND, headers: new Headers() };
};
const PROJECT = { id: "p1", name: "Cats", type: "detection", classes: [] };
const STATE = {
  kind: "boxes", type: "detection", format: "coco", path: "/a.json",
  imagesFolder: "", stripPrefix: false, polygonsAsBoxes: false,
};
const FOUND = {
  images: 2, with_boxes: 1, without_boxes: 1, boxes: 3, polygons: 0, sets: [], format: "coco", groups: [],
  missing: [], missing_count: 0, ambiguous: [], ambiguous_count: 0, unreadable: [], unreadable_count: 0,
  orphans: 0, prefix: null, refused: {}, complete: 0, unlisted: 0, flags: {}, clipped: 0, names_file: null,
  masks: 0, with_shapes: 0, without_shapes: 0, shapes: 0,
};
const open = (found, state = STATE) => {
  mod.openPreview(PROJECT, { ...state }, { ...FOUND, ...found }, () => 1, []);
  return document.body.querySelector("dialog");
};
const applyOf = (d) => d.querySelector(".dialog-foot .btn-primary");
"""


@needs_node
def test_the_boxes_import_blocks_only_the_polygon_dead_end():
    """Images alone can still be imported; only polygons left out stop the button."""
    shown = dom_run(
        PREVIEW,
        SETUP
        + """
        const blocked = (found) => applyOf(open(found)).disabled;
        const only = { boxes: 0, complete: 0, refused: { box_shape: 3 } };
        return [
          blocked(only),
          blocked({ ...only, complete: 1 }),
          blocked({ boxes: 0, complete: 0, refused: {} }),
          blocked({ boxes: 4, refused: { box_shape: 3 } }),
          blocked({ images: 0 }),
        ];
        """,
    )
    assert shown == [True, False, False, False, True]


@needs_node
def test_the_polygon_option_of_a_yolo_import_shows_only_when_the_folder_has_polygons():
    """A folder of plain boxes gets no polygon option."""
    shown = dom_run(
        PREVIEW,
        SETUP
        + """
        const yolo = { ...STATE, format: "yolo" };
        const hiddenFor = (polygons) => open({ format: "yolo", polygons }, yolo)
          .querySelector("#boxes-polygons").closest(".labeled-listed").hidden;
        return [hiddenFor(0), hiddenFor(2)];
        """,
    )
    assert shown == [True, False]


@needs_node
def test_the_shapes_import_counts_in_the_singular_and_the_apply_says_it_started():
    """1 mask is not plural, and the apply button tells that the import is starting."""
    shown = dom_run(
        PREVIEW,
        "globalThis.fetch = async () => ({ ok: true, status: 200, json: async () => ("
        + WORDS
        + ") });\nawait (await import("
        + I18N_URL
        + """)).setLanguage("en", false);
        """
        + SETUP.replace("globalThis.fetch = async", "const unused = async")
        + """
        const shapes = { ...STATE, kind: "shapes", type: "segmentation" };
        const one = open({ masks: 1, polygons: 0, with_shapes: 1, without_shapes: 0 }, shapes);
        const text = one.querySelector(".labeled-facts").textContent;
        return text;
        """,
    )
    assert "1 mask" in shown and "1 masks" not in shown


@needs_node
def test_the_import_dialog_clears_the_path_error_and_the_polygon_option_when_the_format_changes():
    """The message and the red field belonged to the path of the other format."""
    shown = dom_run(
        SOURCE,
        SETUP
        + """
        mod.openSource("boxes", PROJECT, () => 1, null, []);
        const d = document.body.querySelector("dialog");
        d.querySelector(".dialog-foot .btn-primary").click();
        await tick();
        const before = [d.querySelector("#boxes-error").textContent, d.querySelector("#boxes-path").getAttribute("aria-invalid")];
        const yolo = d.querySelector("#boxes-format-yolo");
        yolo.checked = true;
        yolo.dispatchEvent(new Event("change", { bubbles: true }));
        return [before, d.querySelector("#boxes-error").textContent, d.querySelector("#boxes-path").getAttribute("aria-invalid")];
        """,
    )
    assert shown == [["ui.boximport.empty.coco", "true"], "", None]


@needs_node
def test_enter_in_the_path_field_starts_the_preview():
    shown = dom_run(
        SOURCE,
        SETUP
        + """
        mod.openSource("boxes", PROJECT, () => 1, null, []);
        const d = document.body.querySelector("dialog");
        d.setAttribute("open", "");  // the stub keeps `open` as a property, the page looks for the attribute
        d.querySelector("#boxes-path").value = "/a.json";
        d.querySelector("#boxes-path").dispatchEvent(Object.assign(new Event("keydown", { cancelable: true }), { key: "Enter" }));
        await tick();
        await tick();
        return calls.map((call) => call.url);
        """,
    )
    assert shown == ["/api/projects/p1/labeled-import/boxes/preview"]


@needs_node
def test_the_classes_of_a_run_are_listed_by_count_with_the_most_examples_first():
    shown = dom_run(
        ("components", "train-panel.js"),
        """
        const classes = [{ id: "a", name: "ant", color: "#111" }, { id: "b", name: "bee", color: "#222" },
          { id: "c", name: "cat", color: "#333" }];
        const list = mod.examplesList(classes, { a: 2, b: 9, c: 0 });
        return list.querySelectorAll(".class-chip").map((chip) => chip.textContent);
        """,
    )
    assert len(shown) == 2
    assert "bee" in shown[0] and "ant" in shown[1]
