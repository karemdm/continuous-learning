# ruff: noqa: E501 (lines of JavaScript)
import json
import re

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import CATALOG_FILE, needs_node

from continuous_learning.web.pages import STATIC_DIR

MODULE = ("components", "boxes", "box-shortcuts.js")
HOTKEYS_URL = json.dumps(STATIC_DIR.joinpath("js", "shell", "hotkeys.js").as_uri())

SETUP = (
    """
const quiet = () => new Proxy(function () {}, {
  get: (target, key) => (key === Symbol.toPrimitive ? () => 0 : key === "then" ? undefined : quiet()),
  apply: () => quiet(),
});
const hotkeys = await import("""
    + HOTKEYS_URL
    + """);
const done = [];
const edge = { value: false };
const make = (over = {}) => new Proxy({
  shaped: false,
  say: (key) => key,
  signal: new AbortController().signal,
  canvas: { element: document.createElement("div") },
  review: { count: () => 0, active: () => false, editing: () => false },
  editor: {
    atEdge: () => edge.value,
    walk: (step) => { done.push(["walk", step]); return null; },
    selected: () => ({ id: "b1" }),
    selectedIds: () => ["b1"],
    nudge: (dx, dy) => done.push(["nudge", dx, dy]),
    describe: () => "",
  },
  draw: { isOpen: () => false },
  ...over,
}, { get: (target, key) => (key in target ? target[key] : quiet()) });
const press = (code, extra = {}) => {
  const event = { code, key: "", target: document.body, shiftKey: false, ctrlKey: false, metaKey: false,
    altKey: false, defaultPrevented: false, preventDefault() { this.defaultPrevented = true; }, ...extra };
  document.listeners.keydown.forEach((fn) => fn(event));
  return event.defaultPrevented;
};
hotkeys.initHotkeys();
"""
)
HINT_KEYS = (
    "ui.boxes.selected_keys",
    "ui.boxes.selected_many_keys",
    "ui.boxes.canvas_keys",
    "ui.shapes.canvas_keys",
    "ui.shapes.pen_keys",
    "ui.boxes.review_keys",
    "ui.boxreview.editing",
    "ui.maskreview.editing",
)


def test_the_handlers_take_their_keys_from_the_catalog_and_every_key_is_used_and_named():
    catalog = CATALOG_FILE.read_text(encoding="utf-8")
    ids = re.findall(r'fixed\("([\w.]+)"', catalog)
    texts = re.findall(r'fixed\("[\w.]+", "[^"]*", "([\w.]+)"', catalog)
    assert len(ids) == len(set(ids)) and len(ids) == len(texts)
    sources = "".join(
        path.read_text(encoding="utf-8") for path in (STATIC_DIR / "js").rglob("*.js") if path != CATALOG_FILE
    )
    for name in ids:
        used = f'"{name}"' in sources or (name.startswith("box.flag_") and "`box.flag_${name}`" in sources)
        assert used, f"{name} is not used by any handler"
    for name in set(re.findall(r'(?:pageKey|keyMatch|keyIs)\("([\w.]+)"', sources)):
        assert name in ids, f"{name} is not in the catalog"
    for lang in ("en", "pt"):
        words = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{lang}.json").read_text(encoding="utf-8"))
        assert all(key in words for key in texts), lang
    # no handler of the Label screens writes a key of the catalog again
    for name in ("boxes/box-shortcuts.js", "label/label-wire.js"):
        body = (STATIC_DIR / "js" / "components" / name).read_text(encoding="utf-8")
        assert not re.search(r'event\.code === "Key', body), name


@needs_node
def test_tab_walks_the_boxes_from_the_image_until_the_edge_and_never_from_the_page():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const screen = make();
        mod.registerKeys(screen);
        const fromPage = press("Tab");
        const inside = press("Tab", { target: screen.canvas.element });
        const backwards = press("Tab", { shiftKey: true, target: screen.canvas.element });
        edge.value = true;
        const atEdge = press("Tab", { target: screen.canvas.element });
        return { done, fromPage, inside, backwards, atEdge };
        """,
    )
    assert shown["done"] == [["walk", 1], ["walk", -1]]
    assert shown["inside"] is True and shown["backwards"] is True
    assert shown["fromPage"] is False  # the page is not the image: Tab goes to the next control
    assert shown["atEdge"] is False  # the key keeps its normal job: the focus moves on


@needs_node
def test_the_arrows_nudge_the_selected_box_by_one_pixel_and_ten_with_shift():
    done = dom_run(
        MODULE,
        SETUP
        + """
        mod.registerKeys(make());
        press("ArrowRight");
        press("ArrowUp", { shiftKey: true });
        return done;
        """,
    )
    assert done == [["nudge", 1, 0], ["nudge", 0, -10]]


@needs_node
def test_ctrl_a_selects_every_box_unless_a_field_has_the_focus_and_the_list_names_the_clicks():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const s = make();
        s.editor.selectAll = () => done.push(["all"]);
        mod.registerKeys(s);
        press("KeyA", { ctrlKey: true });
        const field = document.createElement("input");
        document.body.append(field);
        press("KeyA", { ctrlKey: true, target: field });
        const rows = hotkeys.listHotkeys().filter((row) => row.group === "boxes").map((row) => row.label);
        return { done, rows };
        """,
    )
    assert shown["done"] == [["all"]]
    assert {"Ctrl / ⌘ + A", "Shift / Ctrl", "Shift"} <= set(shown["rows"])


@needs_node
def test_w_toggles_the_error_layer_while_reviewing_and_in_a_segmentation_type_too():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const toggled = [];
        const parts = (over) => make({
          errorLayer: { button: { hidden: false }, toggle: () => toggled.push("errors") },
          ...over,
        });
        const hold = (s, extra = {}) => mod.keydownHeld(s, { code: "KeyW", key: "w", repeat: false,
          target: document.body, shiftKey: false, ctrlKey: false, metaKey: false, altKey: false, ...extra });
        hold(parts({}));
        hold(parts({ review: { active: () => true } }));
        hold(parts({ shaped: true }));
        hold(parts({ errorLayer: { button: { hidden: true }, toggle: () => toggled.push("hidden") } }));
        hold(parts({}), { code: "KeyE", key: "e" });
        return toggled;
        """,
    )
    # E corrects a suggestion and is the eraser: Compare never takes it
    assert shown == ["errors", "errors", "errors"]


@needs_node
def test_the_label_shortcuts_are_grouped_and_a_detection_type_lists_no_brush_key():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const groups = (shaped) => {
          const controller = new AbortController();
          mod.registerKeys(make({ shaped, signal: controller.signal, errorLayer: { button: { hidden: false } } }));
          const rows = hotkeys.listHotkeys();
          controller.abort();
          return rows;
        };
        const boxes = groups(false);
        const shapes = groups(true);
        const of = (rows, label) => rows.filter((row) => row.label === label).map((row) => row.group);
        return {
          missing: [...boxes, ...shapes].filter((row) => row.group === null).map((row) => row.label),
          boxGroups: [...new Set(boxes.map((row) => row.group))].sort(),
          shapeGroups: [...new Set(shapes.map((row) => row.group))].sort(),
          enter: of(shapes, "Enter"),
          w: of(boxes, "W"),
          tools: shapes.filter((row) => row.group === "tools").map((row) => row.label),
        };
        """,
    )
    assert shown["missing"] == []
    assert "brush" not in shown["boxGroups"] and "segment" not in shown["boxGroups"]
    assert "boxes" in shown["boxGroups"] and "shapes" not in shown["boxGroups"]
    assert {"shapes", "brush", "segment", "suggestions"} <= set(shown["shapeGroups"])
    assert shown["w"] == ["view"]
    # the mouse ways of click-to-segment are listed beside its key
    assert set(shown["tools"]) == {"S", "R", "E", "V", "P", "Alt + click / Right click", "Drag"}
    assert {"brush", "segment", "shapes"} <= set(shown["enter"])


@needs_node
def test_space_pans_while_it_is_down_and_gives_the_tool_back_and_h_hides_the_shapes():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const tools = [];
        const hidden = [];
        const s = make({
          toolBeforeSpace: null,
          hideKey: null,
          editor: { tool: () => "box", setTool: (tool) => tools.push(tool) },
          shapes: { allHidden: () => false, setAllHidden: (on) => hidden.push(on) },
          rail: { element: document.createElement("div"), setPressed() {} },
          project: { type: "detection" },
          draw: { isOpen: () => false, setTool() {} },
        });
        const key = (code, extra = {}) => ({ code, key: "", repeat: false, target: document.body, shiftKey: false, ctrlKey: false,
          metaKey: false, altKey: false, preventDefault() {}, ...extra });
        mod.keydownHeld(s, key("Space"));
        mod.keyupHeld(s, key("Space"));
        mod.keydownHeld(s, key("KeyH"));
        mod.keyupHeld(s, key("KeyH"));
        return { tools, hidden };
        """,
    )
    assert shown["tools"] == ["pan", "box"]
    assert shown["hidden"] == [True]


@needs_node
def test_esc_with_nothing_to_cancel_leaves_full_screen_before_it_takes_the_select_tool():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        window.dispatchEvent = () => true;
        const s = make({ editor: { cancel: () => false, selected: () => null, selectedIds: () => [] } });
        mod.registerKeys(s);
        document.body.setAttribute("data-label-full", "");
        const inFull = press("Escape", { key: "Escape" });
        const left = !document.body.hasAttribute("data-label-full");
        return { inFull, left };
        """,
    )
    assert shown == {"inFull": True, "left": True}


@needs_node
def test_esc_lets_go_of_the_selected_box_and_then_the_arrows_change_image():
    done = dom_run(
        MODULE,
        SETUP
        + """
        const picked = { value: { id: "b1" } };
        const s = make({
          editor: { cancel: () => false, selected: () => picked.value, select: (box) => { picked.value = box; },
            selectedIds: () => (picked.value ? [picked.value.id] : []),
            nudge: (dx, dy) => done.push(["nudge", dx, dy]) },
          queue: { current: () => ({ id: "i1" }), move: (step) => done.push(["image", step]) },
        });
        mod.registerKeys(s);
        press("ArrowRight");
        press("Escape", { key: "Escape" });
        press("ArrowRight");
        press("ArrowLeft");
        return done;
        """,
    )
    assert done == [["nudge", 1, 0], ["image", 1], ["image", -1]]


def test_the_hints_of_a_selected_box_say_how_to_change_image():
    for lang, words in (("en", "change image"), ("pt", "mudam de imagem")):
        texts = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{lang}.json").read_text(encoding="utf-8"))
        for key in HINT_KEYS:
            assert "← " in texts[key] and words in texts[key], (lang, key)


@needs_node
def test_t_is_listed_only_when_the_project_has_another_annotation_type():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const listed = (types) => {
          const controller = new AbortController();
          mod.registerKeys(make({ signal: controller.signal, project: { typeList: types.map((id) => ({ id })) } }));
          const rows = hotkeys.listHotkeys().filter((row) => row.description === "ui.boxes.keys.type").length;
          controller.abort();
          return rows;
        };
        return { one: listed(["detection"]), two: listed(["detection", "segmentation"]) };
        """,
    )
    assert shown == {"one": 0, "two": 1}
