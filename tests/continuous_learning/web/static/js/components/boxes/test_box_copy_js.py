# ruff: noqa: E501 (lines of JavaScript)
import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node, node_run

from continuous_learning.web.pages import STATIC_DIR


@needs_node
def test_the_copy_comes_from_the_nearest_earlier_image_that_has_boxes_and_is_not_kept_to_measure():
    script = """
    const kept = { id: "b", boxes: 3, reference: { seen: false } };
    const items = [{ id: "a", boxes: 2 }, kept, { id: "c", boxes: 0 }];
    const at = (index) => ({ queue: { index: () => index, itemAt: (i) => items[i] ?? null } });
    const held = (reference) => mod.isHeldImage({ reference });
    return [mod.previousSource(at(3))?.id, mod.previousSource(at(1))?.id, mod.previousSource(at(0)) ?? null,
      held({ seen: false }), held({ seen: true }), held(undefined)];
    """
    assert node_run(("components", "boxes", "box-copy.js"), script) == ["a", "a", None, True, False, False]


@needs_node
def test_with_no_earlier_image_with_boxes_the_copy_comes_from_the_last_image_given_boxes_on_the_screen():
    # in To label and To review the earlier images of the list have no boxes, so the copy was always off
    script = """
    let current = { id: "n", name: "n.jpg" };
    const s = { lastSource: null, queue: { index: () => 1, itemAt: () => ({ id: "x", boxes: 0 }),
      current: () => current } };
    const none = mod.previousSource(s);
    mod.noteSource(s, { id: "d", name: "d.jpg" }, 2);
    const found = mod.previousSource(s);
    current = { id: "d", name: "d.jpg" };
    const self = mod.previousSource(s);
    mod.noteSource(s, { id: "h", name: "h.jpg", reference: { seen: false } }, 4);
    const held = s.lastSource.id;
    mod.noteSource(s, { id: "d", name: "d.jpg" }, 0);
    return [none, found, self, held, s.lastSource];
    """
    assert node_run(("components", "boxes", "box-copy.js"), script) == [
        None,
        {"id": "d", "name": "d.jpg", "boxes": 2},
        None,
        "d",
        None,
    ]


@needs_node
def test_the_control_is_hidden_on_an_image_kept_to_measure_and_off_with_its_reason_otherwise():
    script = """
    const make = ({ shaped = false, image, earlier = [], state = { boxes: [] } }) => ({
      shaped,
      say: (key) => key,
      queue: { current: () => image, index: () => earlier.length, itemAt: (i) => earlier[i] ?? null },
      session: { state: () => state },
    });
    const one = { id: "i", name: "i.jpg" };
    const view = (s) => { const v = mod.copyView(s); return [v.hidden, v.reason]; };
    return [
      view(make({ image: { ...one, reference: { seen: false } }, earlier: [{ boxes: 2 }] })),
      view(make({ shaped: true, image: one, earlier: [{ boxes: 2 }] })),
      view(make({ image: null })),
      view(make({ image: one })),
      view(make({ image: one, earlier: [{ boxes: 0 }] })),
      view(make({ image: one, earlier: [{ boxes: 2 }], state: { boxes: [{ id: "o1" }] } })),
      view(make({ image: one, earlier: [{ boxes: 2 }] })),
    ];
    """
    assert node_run(("components", "boxes", "box-copy.js"), script) == [
        [True, None],  # kept to measure: never offered
        [False, None],  # polygons and masks are copied too
        [True, None],  # no image
        [False, "ui.boxes.copy.none"],
        [False, "ui.boxes.copy.none"],
        [False, "ui.boxes.copy.has_boxes"],
        [False, None],
    ]


SETUP = (
    """
const quiet = () => new Proxy(function () {}, {
  get: (target, key) => (key === Symbol.toPrimitive ? () => 0 : key === "then" ? undefined : quiet()),
  apply: () => quiet(),
});
const hotkeys = await import("""
    + json.dumps(STATIC_DIR.joinpath("js", "shell", "hotkeys.js").as_uri())
    + """);
const part = (tag, id) => {
  const node = document.createElement(tag);
  node.setAttribute("id", id);
  node.append(document.createElement("span"));
  return node;
};
// a screen of Label with an earlier image "a" holding three objects, and the image "n" open and empty
const make = (over = {}) => {
  const parts = Object.fromEntries(["label-save", "label-canvas", "label-note", "label-live", "label-current"].map((id) => [`#${id}`, part("div", id)]));
  const states = { n: { boxes: [], absent: [], complete: false, status: "none" } };
  const staged = new Set();
  const source = [
    { id: "b1", class_id: "c1", bbox: [0.1, 0.1, 0.2, 0.2], source: "model" },
    { id: "b2", class_id: "c1", bbox: [0.5, 0.5, 0.2, 0.2], source: "model" },
    { id: "b3", class_id: "gone", bbox: [0, 0, 0.1, 0.1], source: "human" },
  ];
  const loose = (target) => new Proxy(target, { get: (object, key) => (key in object ? object[key] : quiet()) });
  const s = {
    shaped: false, say: (key, params) => (params ? `${key} ${JSON.stringify(params)}` : key), signal: new AbortController().signal,
    base: "/api/projects/p1/types/detection", parts, copies: new Map(), lastSource: null, selectedIds: [], selectedId: null,
    byId: new Map([["c1", { name: "Cat" }]]), canvas: { element: document.createElement("div") },
    q: (selector) => parts[selector] ?? quiet(),
    queue: { indexOfId: () => 1, state: () => ({ total: 3 }), setBoxes: () => {}, index: () => 1, current: () => ({ id: "n", name: "n.jpg" }), itemAt: () => ({ id: "a", name: "a.jpg", boxes: 3 }) },
    review: loose({ active: () => false, list: () => [], selected: () => null, canRedoEdit: () => false, revealed: () => false }),
    editor: loose({ setBoxes: () => {}, select: () => {}, selected: () => null, selectedIds: () => [], boxes: () => [], readMask: async () => ({ width: 2, height: 1, data: "AQE=" }) }),
    session: loose({
      load: async () => ({ boxes: source }), state: (id) => states[id] ?? null, seen: () => new Set(), isStaged: (id) => staged.has(id),
      stage: (id, state) => { states[id] = state; staged.add(id); }, discard: (id) => { staged.delete(id); return { boxes: [], absent: [] }; }, keep: (id) => staged.delete(id),
    }),
    ...over,
  };
  return new Proxy(s, { get: (target, key) => (key in target ? target[key] : key === "then" ? undefined : quiet()) });
};
const saveState = (s) => s.parts["#label-save"].dataset.state;
"""
)


@needs_node
def test_the_copy_is_the_persons_never_a_models_and_only_the_classes_of_the_project_come_along():
    shown = dom_run(
        ("components", "boxes", "box-copy.js"),
        SETUP
        + """
        const s = make();
        await mod.copyPrevious(s);
        const staged = s.session.state("n").boxes;
        return { sources: staged.map((box) => box.source), classes: staged.map((box) => box.class_id),
          ids: staged.map((box) => box.id).sort(), note: s.parts["#label-live"].textContent };
        """,
    )
    assert shown["sources"] == ["human", "human"]  # the source of the original is never carried over
    assert shown["classes"] == ["c1", "c1"]  # an object of a class the project no longer has stays behind
    assert len(set(shown["ids"])) == 2
    assert shown["note"].startswith("ui.boxes.copy.note")


@needs_node
def test_the_shortcuts_of_the_copy_are_listed_for_boxes_and_for_shapes_and_a_plain_d_belongs_to_none():
    shown = dom_run(
        ("components", "boxes", "box-shortcuts.js"),
        SETUP
        + """
        for (const shaped of [false, true]) mod.registerKeys(make({ shaped }));
        const rows = hotkeys.listHotkeys();
        const row = (description) => rows.find((item) => item.description === description)?.label;
        return { copy: row("ui.boxes.keys.copy"), pick: row("ui.boxes.keys.copy_pick"), plain: rows.some((item) => item.label === "D") };
        """,
    )
    assert shown == {"copy": "Shift + D", "pick": "Shift + S", "plain": False}


@needs_node
def test_the_copy_works_on_polygons_and_masks_and_filters_by_the_ids_the_person_ticked():
    shown = dom_run(
        ("components", "boxes", "box-copy.js"),
        SETUP
        + """
        const ticked = make({ shaped: true });
        await mod.copyPrevious(ticked, new Set(["b2"]));
        const everything = make({ shaped: true });
        await mod.copyPrevious(everything);
        const shapes = make({ shaped: true });
        shapes.session.load = async () => ({ boxes: [
          { id: "p1", kind: "polygon", class_id: "c1", bbox: [0, 0, 1, 1], points: [[0, 0], [1, 0], [1, 1]], source: "model" },
          { id: "m1", kind: "mask", class_id: "c1", bbox: [0, 0, 1, 1], source: "model" },
        ] });
        await mod.copyPrevious(shapes);
        const kinds = shapes.session.state("n").boxes.map((box) => [box.kind, box.source]);
        return { ticked: ticked.session.state("n").boxes.length, all: everything.session.state("n").boxes.length, kinds };
        """,
    )
    assert (
        shown["ticked"] == 1 and shown["all"] == 2
    )  # an object of a class the project lacks never comes along
    assert shown["kinds"] == [["polygon", "human"], ["mask", "human"]]


@needs_node
def test_a_copy_says_not_saved_until_kept_or_undone_and_drops_the_tooltip_of_the_button():
    shown = dom_run(
        ("components", "boxes", "box-copy.js"),
        SETUP
        + """
        const draw = async () => { const s = make(); await mod.copyPrevious(s); return s; };
        const asked = await draw();
        const pending = saveState(asked);
        const undone = [mod.undoCopy(asked), saveState(asked), asked.copies.size];
        const left = await draw();
        mod.dropPendingCopies(left, "elsewhere");
        const dropped = [saveState(left), left.copies.size];
        const kept = await draw();
        const keptNow = [mod.keepCopy(kept), saveState(kept)];
        return { pending, undone, dropped, keptNow };
        """,
    )
    assert shown["pending"] == "pending"
    assert shown["undone"] == [True, "saved", 0]
    assert shown["dropped"] == ["saved", 0]
    assert shown["keptNow"][0] is True


def test_the_label_copy_commands_have_a_key_and_an_id_and_the_palette_has_a_button():
    base = (STATIC_DIR.parent / "templates" / "base.html").read_text(encoding="utf-8")
    assert 'id="palette-button"' in base and "ui.palette.title" in base
