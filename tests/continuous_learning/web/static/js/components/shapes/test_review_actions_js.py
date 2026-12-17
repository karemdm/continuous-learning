import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import STATIC_DIR, needs_node

MODULE = ("components", "shapes", "review-actions.js")
I18N_URL = json.dumps(STATIC_DIR.joinpath("js", "shell", "i18n.js").as_uri())

SETUP = (
    """
const TEXTS = {
  "ui.maskreview.describe": "Suggestion, {name}, {level}, {kind} {index} of {total}.",
  "ui.maskreview.kind.mask": "mask", "ui.maskreview.kind.region": "region",
  "ui.learn.level.likely": "Likely", "ui.learn.level.uncertain": "Uncertain",
  "ui.maskreview.fix.crumb": "Only a crumb is left.", "ui.maskreview.fix.empty": "Nothing is left.",
};
globalThis.fetch = async () => ({ ok: true, status: 200, json: async () => TEXTS });
await (await import("""
    + I18N_URL
    + """)).setLanguage("en", false);
const toasts = document.createElement("div");
toasts.setAttribute("id", "toasts");
document.body.append(toasts);
const toastTexts = () => toasts.querySelectorAll(".toast-message").map((n) => n.textContent.trim());
const canvases = [];
const images = [];
Element.prototype.getContext = function () {
  return { putImageData: (image) => { this.image = image; }, createImageData: (w,
    h) => ({ data: new Uint8ClampedArray(w * h * 4) }) };
};
Element.prototype.toDataURL = function () {
  canvases.push(this);
  return `data:image/png;base64,${this.width}x${this.height}`;
};
globalThis.ImageData = class { constructor(data, width, height) { Object.assign(this, { data, width,
  height }); } };
globalThis.Image = class {
  constructor() { images.push(this); }
  decode() { return new Promise(() => {}); }
};
const names = { c1: { id: "c1", name: "Snow", color: "#ff0000" }, c2: { id: "c2", name: "Rock",
  color: "#0000ff" } };
const it = (id, extra = {}) => ({ id, bbox: [0, 0, 1, 1], class_id: "c1", level: "likely", kind: "mask",
  ...extra });
const make = (items, over = {}) => ({
  base: "/api/projects/p1/types/masks", shape: mod.MASK_SHAPE, items, edits: new Map(), hiddenIds: new Set(),
  revealed: new Set(), isolatedClass: null, hoverId: null, selectedId: null, editing: false,
  found: { provides_scores: false }, threshold: 0, levels: new Set(["likely", "uncertain"]),
  size: { width: 1, height: 1 }, classOf: (id) => names[id] ?? null, imageId: () => "img1", onChange() {},
  surface: document.createElement("div"), fix: { touched: (item) => Boolean(item.touchedFlag) }, ...over,
});
const reds = (canvas) => Array.from(canvas.image.data).filter((_, i) => i % 4 === 0);
"""
)


@needs_node
def test_the_adapter_names_the_list_of_masks_and_cannot_be_changed():
    found = dom_run(
        MODULE,
        SETUP
        + """
const shape = mod.MASK_SHAPE;
try { shape.key = "boxes"; } catch { /* a frozen object refuses the change */ }
return [shape.key, Object.isFrozen(shape), shape.notice,
  ["render", "describe", "waiting", "reachable", "classIdOf", "operation", "refuse", "afterShow"]
    .map((name) => typeof shape[name])];
""",
    )
    assert found == [
        "masks",
        True,
        {},
        ["function"] * 8,
    ]


@needs_node
def test_the_adapter_gives_the_words_the_shared_review_needs():
    found = dom_run(
        MODULE,
        SETUP
        + """
return [Object.keys(mod.MASK_SHAPE.words).sort(), Object.values(mod.MASK_SHAPE.words)
  .every((key) => key.startsWith("ui.maskreview."))];
""",
    )
    assert found == [
        [
            "accepted",
            "acceptedAll",
            "acceptedAllDone",
            "changed",
            "conflict",
            "corrected",
            "next",
            "rejected",
        ],
        True,
    ]


@needs_node
def test_the_adapter_lists_what_waits_and_what_can_be_reached_with_the_derived_rules():
    found = dom_run(
        MODULE,
        SETUP
        + """
const s = make([it("a"), it("b", { pending: true }), it("c"), it("d")]);
s.hiddenIds.add("c");
const shape = mod.MASK_SHAPE;
s.edits.set("d", "c2");
return [shape.waiting(s).map((i) => i.id), shape.reachable(s).map((i) => i.id),
  shape.classIdOf(s, s.items[3]), shape.classIdOf(s, s.items[0])];
""",
    )
    assert found == [["a", "c", "d"], ["a", "d"], "c2", "c1"]


@needs_node
def test_the_adapter_describes_and_draws_the_suggestions_through_the_drawing_module():
    found = dom_run(
        MODULE,
        SETUP
        + """
const s = make([it("a"), it("b", { kind: "region", level: "uncertain" })]);
mod.MASK_SHAPE.render(s);
return [mod.MASK_SHAPE.describe(s, s.items[1]), s.surface.children.map((n) => n.dataset.sg)];
""",
    )
    assert found == ["Suggestion, Snow, Uncertain, region 2 of 2.", ["a", "b"]]


@needs_node
def test_rejecting_sends_only_the_id_and_the_reject_action_even_for_a_changed_suggestion():
    found = dom_run(
        MODULE,
        SETUP
        + """
const s = make([it("a", { set: Uint8Array.of(1), setSize: { width: 1, height: 1 }, touchedFlag: true })]);
s.edits.set("a", "c2");
return mod.MASK_SHAPE.operation(s, s.items[0], true);
""",
    )
    assert found == {"id": "a", "action": "reject"}


@needs_node
def test_accepting_an_untouched_suggestion_sends_accept_with_nothing_else():
    found = dom_run(
        MODULE,
        SETUP
        + """
const s = make([it("a", { set: Uint8Array.of(1), setSize: { width: 1, height: 1 } }), it("b")]);
s.edits.set("a", "c1");
return [mod.MASK_SHAPE.operation(s, s.items[0], false), mod.MASK_SHAPE.operation(s, s.items[1], false)];
""",
    )
    assert found == [{"id": "a", "action": "accept"}, {"id": "b", "action": "accept"}]


@needs_node
def test_a_changed_class_is_sent_as_a_correction_with_the_new_class():
    found = dom_run(
        MODULE,
        SETUP
        + """
const s = make([it("a")]);
s.edits.set("a", "c2");
return mod.MASK_SHAPE.operation(s, s.items[0], false);
""",
    )
    assert found == {"id": "a", "action": "correct", "class_id": "c2"}


@needs_node
def test_repainted_pixels_are_sent_as_a_png_the_size_of_the_image_with_white_where_set():
    found = dom_run(
        MODULE,
        SETUP
        + """
const item = it("a", { set: Uint8Array.of(1, 0), setSize: { width: 2, height: 1 }, touchedFlag: true });
const s = make([item], { size: { width: 2, height: 1 } });
const op = mod.MASK_SHAPE.operation(s, item, false);
return [op, reds(canvases[0])];
""",
    )
    assert found == [{"id": "a", "action": "correct", "png": "2x1"}, [255, 0]]


@needs_node
def test_a_png_on_a_smaller_grid_is_scaled_up_to_the_size_of_the_image():
    found = dom_run(
        MODULE,
        SETUP
        + """
const item = it("a", { set: Uint8Array.of(1, 0), setSize: { width: 2, height: 1 }, touchedFlag: true });
const s = make([item], { size: { width: 4, height: 2 } });
const op = mod.MASK_SHAPE.operation(s, item, false);
return [op.png, reds(canvases[0])];
""",
    )
    assert found == ["4x2", [255, 255, 0, 0, 255, 255, 0, 0]]


@needs_node
def test_a_png_keeps_the_grid_of_the_suggestion_while_the_size_of_the_image_is_unknown():
    found = dom_run(
        MODULE,
        SETUP
        + """
const item = it("a", { set: Uint8Array.of(1, 1, 0, 0), setSize: { width: 2, height: 2 }, touchedFlag: true });
const s = make([item]);
return mod.MASK_SHAPE.operation(s, item, false).png;
""",
    )
    assert found == "2x2"


@needs_node
def test_repainted_pixels_and_a_new_class_go_in_the_same_answer():
    found = dom_run(
        MODULE,
        SETUP
        + """
const item = it("a", { set: Uint8Array.of(1), setSize: { width: 1, height: 1 }, touchedFlag: true });
const s = make([item]);
s.edits.set("a", "c2");
return mod.MASK_SHAPE.operation(s, item, false);
""",
    )
    assert found == {"id": "a", "action": "correct", "png": "1x1", "class_id": "c2"}


@needs_node
def test_a_repaint_that_left_nothing_is_refused_with_a_message():
    found = dom_run(
        MODULE,
        SETUP
        + """
const item = it("a", { set: new Uint8Array(4), original: Uint8Array.of(1, 1, 0, 0), touchedFlag: true });
const s = make([item]);
return [mod.MASK_SHAPE.refuse(s, item, false), toastTexts()];
""",
    )
    assert found[0] is True and found[1][0].endswith("Nothing is left.")


@needs_node
def test_a_repaint_that_left_only_a_crumb_is_refused_with_another_message():
    found = dom_run(
        MODULE,
        SETUP
        + """
const set = new Uint8Array(4000);
const original = new Uint8Array(4000).fill(1);
set[0] = 1;
const item = it("a", { set, original, touchedFlag: true });
const s = make([item]);
return [mod.MASK_SHAPE.refuse(s, item, false), toastTexts()];
""",
    )
    assert found[0] is True and found[1][0].endswith("Only a crumb is left.")


@needs_node
def test_a_reject_an_untouched_suggestion_or_a_real_repaint_is_not_refused():
    found = dom_run(
        MODULE,
        SETUP
        + """
const empty = it("a", { set: new Uint8Array(4), original: Uint8Array.of(1, 1, 0, 0), touchedFlag: true });
const plain = it("b", { set: new Uint8Array(4), original: Uint8Array.of(1, 1, 0, 0) });
const outside = it("c", { set: Uint8Array.of(0, 0, 0, 1), original: Uint8Array.of(1, 1, 0, 0),
  touchedFlag: true });
const noPixels = it("d", { touchedFlag: true });
const s = make([empty, plain, outside, noPixels]);
const refuse = (item, reject) => mod.MASK_SHAPE.refuse(s, item, reject);
return [refuse(empty, true), refuse(plain, false), refuse(outside, false), refuse(noPixels, false),
  toastTexts()];
""",
    )
    assert found == [False, False, False, False, []]


@needs_node
def test_after_the_suggestions_are_shown_the_pixels_of_each_one_start_loading():
    found = dom_run(
        MODULE,
        SETUP
        + """
const s = make([it("a"), it("b")]);
s.revealed.add("img1");
mod.MASK_SHAPE.afterShow(s, "img1");
return images.map((image) => image.src);
""",
    )
    base = "/api/projects/p1/types/masks/suggestions/img1/masks/"
    assert found == [base + "a.png?include_reference=true", base + "b.png?include_reference=true"]
