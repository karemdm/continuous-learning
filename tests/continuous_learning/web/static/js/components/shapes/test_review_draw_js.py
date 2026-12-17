import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import STATIC_DIR, needs_node

MODULE = ("components", "shapes", "review-draw.js")
I18N_URL = json.dumps(STATIC_DIR.joinpath("js", "shell", "i18n.js").as_uri())

SETUP = (
    """
const TEXTS = {
  "ui.maskreview.describe": "Suggestion, {name}, {level}, {kind} {index} of {total}.",
  "ui.maskreview.kind.mask": "mask", "ui.maskreview.kind.region": "region",
  "ui.learn.level.likely": "Likely", "ui.learn.level.uncertain": "Uncertain",
};
globalThis.fetch = async () => ({ ok: true, status: 200, json: async () => TEXTS });
await (await import("""
    + I18N_URL
    + """)).setLanguage("en", false);
const puts = [];
const drawn = [];
const ctx = {
  createImageData: (w, h) => ({ data: new Uint8ClampedArray(w * h * 4) }),
  putImageData: (image) => puts.push(Array.from(image.data)),
  drawImage: (...args) => drawn.push(args.slice(1)),
  getImageData: (x, y, w, h) => {
    const data = new Uint8ClampedArray(w * h * 4);
    for (let i = 0; i < w * h; i += 1) { data[i * 4] = i % 2 === 0 ? 255 : 0; }
    return { data };
  },
};
Element.prototype.getContext = () => ctx;
const pictures = [];
let decodeFails = false;
globalThis.Image = class {
  constructor() { this.naturalWidth = 4; this.naturalHeight = 2; pictures.push(this); }
  decode() { return decodeFails ? Promise.reject(new Error("bad")) : Promise.resolve(); }
};
const names = { c1: { id: "c1", name: "Snow", color: "#ff0000" }, c2: { id: "c2", name: "Rock",
  color: "#0000ff" } };
const shape = { classIdOf: (s, item) => s.edits.get(item.id) ?? item.class_id, describe: (s,
  item) => `d ${item.id}` };
const make = (items, over = {}) => ({
  base: "/api/projects/p1/types/masks", shape, items, edits: new Map(), hiddenIds: new Set(),
  revealed: new Set(), isolatedClass: null, hoverId: null, selectedId: null, editing: false,
  found: { provides_scores: false }, threshold: 0, levels: new Set(["likely", "uncertain"]),
  classOf: (id) => names[id] ?? null, imageId: () => "img1",
  surface: Object.assign(document.createElement("div"), { rect: { left: 0, top: 0, right: 100,
    bottom: 100, width: 100, height: 100 } }),
  fix: { element: document.createElement("div") }, onChange() { s.changes = (s.changes ?? 0) + 1; }, ...over,
});
const it = (id, bbox, extra = {}) => ({ id, bbox, class_id: "c1", level: "likely", kind: "mask", ...extra });
let s;
"""
)


@needs_node
def test_describe_names_the_class_level_kind_and_place_of_the_suggestion_in_the_review():
    found = dom_run(
        MODULE,
        SETUP
        + """
const a = it("a", [0, 0, 1, 1]);
const b = it("b", [0, 0, 1, 1], { kind: "region", level: "uncertain" });
const pending = it("p", [0, 0, 1, 1], { pending: true });
s = make([a, pending, b]);
return [mod.describe(s, a), mod.describe(s, b)];
""",
    )
    assert found == [
        "Suggestion, Snow, Likely, mask 1 of 2.",
        "Suggestion, Snow, Uncertain, region 2 of 2.",
    ]


@needs_node
def test_describe_uses_the_class_the_person_chose_and_falls_back_to_the_id_of_an_unknown_one():
    found = dom_run(
        MODULE,
        SETUP
        + """
const a = it("a", [0, 0, 1, 1]);
const b = it("b", [0, 0, 1, 1], { class_id: "gone" });
s = make([a, b]);
s.edits.set("a", "c2");
return [mod.describe(s, a), mod.describe(s, b)];
""",
    )
    assert found[0].startswith("Suggestion, Rock, Likely") and found[1].startswith("Suggestion, gone, Likely")


@needs_node
def test_load_fill_asks_for_the_png_of_the_suggestion_and_adds_the_reference_only_when_revealed():
    found = dom_run(
        MODULE,
        SETUP
        + """
const item = it("m 1", [0, 0, 1, 1]);
s = make([item]);
await mod.loadFill(s, "img 1", item);
s.revealed.add("img 1");
await mod.loadFill(s, "img 1", item);
return pictures.map((p) => [p.src, p.decoding]);
""",
    )
    base = "/api/projects/p1/types/masks/suggestions/img%201/masks/m%201.png"
    assert found == [[base, "async"], [base + "?include_reference=true", "async"]]


@needs_node
def test_load_fill_reads_the_pixels_of_the_png_and_draws_again():
    found = dom_run(
        MODULE,
        SETUP
        + """
const item = it("a", [0, 0, 1, 1]);
s = make([item]);
await mod.loadFill(s, "img1", item);
return { set: Array.from(item.set), size: item.setSize, hasPicture: Boolean(item.picture),
  changes: s.changes, drawn: drawn[0] };
""",
    )
    assert found == {
        "set": [1, 0, 1, 0, 1, 0, 1, 0],
        "size": {"width": 4, "height": 2},
        "hasPicture": True,
        "changes": 1,
        "drawn": [0, 0, 4, 2],
    }


@needs_node
def test_load_fill_keeps_a_large_suggestion_on_a_grid_of_at_most_1024_pixels():
    found = dom_run(
        MODULE,
        SETUP
        + """
const item = it("a", [0, 0, 1, 1]);
s = make([item]);
const original = globalThis.Image;
globalThis.Image = class extends original {
  constructor() { super(); this.naturalWidth = 4096; this.naturalHeight = 1024; }
};
await mod.loadFill(s, "img1", item);
return [item.setSize, item.set.length];
""",
    )
    assert found == [{"width": 1024, "height": 256}, 1024 * 256]


@needs_node
def test_load_fill_does_nothing_when_the_png_fails_or_the_image_changed_meanwhile():
    found = dom_run(
        MODULE,
        SETUP
        + """
const item = it("a", [0, 0, 1, 1]);
s = make([item]);
decodeFails = true;
await mod.loadFill(s, "img1", item);
const failed = [item.set, s.changes ?? 0];
decodeFails = false;
await mod.loadFill(s, "other", item);
const moved = [item.set, s.changes ?? 0];
await mod.loadFill(s, "img1", it("gone", [0, 0, 1, 1]));
return [failed, moved, s.changes ?? 0];
""",
    )
    assert found == [[None, 0], [None, 0], 0]


@needs_node
def test_fill_of_waits_for_the_pixels_then_paints_them_in_the_colour_of_the_class():
    found = dom_run(
        MODULE,
        SETUP
        + """
const item = it("a", [0, 0, 1, 1], { setSize: { width: 2, height: 1 }, set: Uint8Array.of(1, 0) });
s = make([item]);
const before = mod.fillOf(s, item);
item.picture = {};
const canvas = mod.fillOf(s, item);
return { before, tag: canvas.tagName, size: [canvas.width, canvas.height], pixels: puts.at(-1),
  opacity: canvas.style.opacity };
""",
    )
    assert found == {
        "before": None,
        "tag": "CANVAS",
        "size": [2, 1],
        "pixels": [255, 0, 0, 255, 0, 0, 0, 0],
        "opacity": "0.32",
    }


@needs_node
def test_fill_of_is_stronger_when_selected_and_repaints_only_when_colour_or_selection_changed():
    found = dom_run(
        MODULE,
        SETUP
        + """
const item = it("a", [0, 0, 1, 1], { picture: {}, setSize: { width: 2, height: 1 }, set: Uint8Array.of(1,
  1) });
s = make([item]);
const first = mod.fillOf(s, item);
const again = mod.fillOf(s, item);
const unchanged = puts.length;
s.selectedId = "a";
const selected = mod.fillOf(s, item);
const afterSelect = [puts.length, selected.style.opacity];
s.edits.set("a", "c2");
mod.fillOf(s, item);
return [first === again, unchanged, first === selected, afterSelect, puts.length, puts.at(-1)];
""",
    )
    assert found == [True, 1, True, [2, "0.55"], 3, [0, 0, 255, 255, 0, 0, 255, 255]]


@needs_node
def test_fill_of_uses_grey_for_a_class_with_no_colour():
    found = dom_run(
        MODULE,
        SETUP
        + """
const item = it("a", [0, 0, 1, 1], { class_id: "gone", picture: {}, setSize: { width: 1, height: 1 },
  set: Uint8Array.of(1) });
s = make([item]);
mod.fillOf(s, item);
return puts.at(-1);
""",
    )
    assert found == [127, 127, 127, 255]


@needs_node
def test_render_draws_the_largest_suggestion_first_so_a_smaller_one_lies_on_top():
    found = dom_run(
        MODULE,
        SETUP
        + """
s = make([it("small", [0.1, 0.1, 0.2, 0.2]), it("big", [0, 0, 1, 1])]);
mod.render(s);
const boxes = s.surface.children;
return [boxes.map((b) => b.dataset.sg), boxes[1].style.left, boxes[1].style.width,
  boxes[0].getAttribute("aria-label"), s.changes];
""",
    )
    assert found == [["big", "small"], "10%", "20%", "d big", 1]


@needs_node
def test_render_leaves_out_hidden_and_filtered_suggestions_and_marks_the_state_of_the_others():
    found = dom_run(
        MODULE,
        SETUP
        + """
s = make([it("a", [0, 0, 1, 1]), it("b", [0, 0, 0.9, 0.9]), it("c", [0, 0, 0.8, 0.8], { pending: true }),
  it("d", [0, 0, 0.7, 0.7], { class_id: "c2" })], { selectedId: "b", hoverId: "c" });
s.hiddenIds.add("a");
s.edits.set("b", "c1");
s.isolatedClass = "c1";
mod.render(s);
const byId = Object.fromEntries(s.surface.children.map((n) => [n.dataset.sg, n.className]));
return byId;
""",
    )
    assert sorted(found) == ["b", "c", "d"]
    assert "is-selected" in found["b"] and "is-edited" in found["b"]
    assert "is-pending" in found["c"] and "is-hovered" in found["c"]
    assert "is-apart" in found["d"] and "is-apart" not in found["b"]


@needs_node
def test_render_marks_a_crowded_surface_as_dense_from_three_suggestions():
    found = dom_run(
        MODULE,
        SETUP
        + """
const boxes = (n) => Array.from({ length: n }, (_, i) => it(`m${i}`, [0, 0, 0.5, 0.5]));
s = make(boxes(2));
mod.render(s);
const two = s.surface.classList.contains("is-dense");
s.items = boxes(3);
mod.render(s);
const three = s.surface.classList.contains("is-dense");
s.hiddenIds.add("m0");
mod.render(s);
return [two, three, s.surface.classList.contains("is-dense")];
""",
    )
    assert found == [False, True, False]


@needs_node
def test_render_puts_the_fills_under_the_outlines_and_the_brush_pad_on_top_while_correcting():
    found = dom_run(
        MODULE,
        SETUP
        + """
const withPixels = it("a", [0, 0, 1, 1], { picture: {}, setSize: { width: 1, height: 1 },
  set: Uint8Array.of(1) });
s = make([withPixels, it("b", [0, 0, 0.5, 0.5])], { selectedId: "a" });
mod.render(s);
const plain = s.surface.children.map((n) => n.tagName + (n.dataset.sg ? `:${n.dataset.sg}` : ""));
s.editing = true;
mod.render(s);
const editing = s.surface.children.map((n) => n.tagName + (n.dataset.sg ? `:${n.dataset.sg}` : ""));
s.selectedId = "b";
mod.render(s);
return [plain, editing, s.surface.children.includes(s.fix.element)];
""",
    )
    assert found == [
        ["CANVAS", "DIV:a", "DIV:b"],
        ["CANVAS", "DIV:a", "DIV:b", "DIV"],
        False,
    ]


@needs_node
def test_paint_hover_marks_only_the_suggestion_under_the_pointer():
    found = dom_run(
        MODULE,
        SETUP
        + """
s = make([it("a", [0, 0, 1, 1]), it("b", [0, 0, 0.5, 0.5])]);
mod.render(s);
const hovered = (n) => n.classList.contains("is-hovered");
const marked = () => s.surface.children.filter(hovered).map((n) => n.dataset.sg);
s.hoverId = "b";
mod.paintHover(s);
const first = marked();
s.hoverId = "a";
mod.paintHover(s);
const second = marked();
s.hoverId = null;
mod.paintHover(s);
return [first, second, marked(), s.changes];
""",
    )
    assert found == [["b"], ["a"], [], 1]
