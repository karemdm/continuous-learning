# ruff: noqa: E501 (lines of JavaScript)
import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node, node_json, read_box_screen, read_static

from continuous_learning.web.pages import STATIC_DIR

MODULE = ("components", "shapes", "shape-words.js")
HINTS = (
    "ui.label.progress.hint",
    "ui.picker.count_hint",
    "ui.review.segment_hint.labeled",
    "ui.status.hint.in_progress",
    "ui.status.empty.in_progress",
    "ui.labelerrors.hint",
    "ui.evaluate.errors.kind.extra",
)


def english():
    """A script that loads the English texts, as the browser does, and the URL of a component."""
    path = json.dumps(str(STATIC_DIR.parents[1] / "i18n" / "en.json"))
    i18n = json.dumps(STATIC_DIR.joinpath("js", "shell", "i18n.js").as_uri())
    return f"""
const texts = JSON.parse((await import("node:fs")).readFileSync({path}, "utf-8"));
globalThis.fetch = async () => ({{ ok: true, status: 200, headers: new Headers(), json: async () => texts }});
await (await import({i18n})).setLanguage("en", false);
const component = (name) => import(new URL(name, {json.dumps(STATIC_DIR.joinpath("js", "components").as_uri() + "/")}).href);
"""


def load(language):
    return json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8"))


@needs_node
def test_the_hints_of_the_label_screen_say_shapes_in_a_segmentation_type():
    # the hints outside `ui.boxes.*` that said "box" for a segmentation type
    shown = dom_run(
        MODULE,
        english()
        + f"return {json.dumps(HINTS)}.map((key) => [mod.shapeKey(key), mod.wordsFor(true)(key), mod.wordsFor(false)(key)]);",
    )
    texts = load("en")
    for hint, (key, shaped, boxed) in zip(HINTS, shown, strict=True):
        assert key == "ui.shapes." + hint.removeprefix("ui.") and shaped == texts[key]
        assert "box" not in shaped.lower() and boxed == texts[hint]


def test_every_hint_has_shape_words_in_both_languages():
    # the text files: no runtime equivalent in Node
    for hint in HINTS:
        for language in ("en", "pt"):
            texts = load(language)
            shaped = texts["ui.shapes." + hint.removeprefix("ui.")]
            assert "box" not in shaped.lower() and "caixa" not in shaped.lower(), hint
            if hint != "ui.labelerrors.hint" or language == "pt":  # the en hint has no box word to replace
                assert "box" in texts[hint].lower() or "caixa" in texts[hint].lower(), hint


@needs_node
def test_the_progress_the_picker_and_the_empty_list_word_their_hints_with_the_words_given():
    shown = dom_run(
        MODULE,
        english()
        + """
        const words = mod.wordsFor(true);
        const { createLabelProgress } = await component("label/label-progress.js");
        const { createClassPicker } = await component("class-picker.js");
        const { emptyList } = await component("review/review-empty.js");
        const picker = createClassPicker({ classes: [{ id: "c1", name: "crack", color: "#f00" }], counts: { c1: 2 }, onPick() {}, words, hint: "ui.picker.count_hint" });
        return [createLabelProgress({ classes: [], words }).element.querySelector(".progress-text").title,
          picker.element.querySelector(".picker-count").title,
          emptyList({ kind: "status", status: "in_progress", hasModel: true, level: null, includeHeld: false, review: null, waiting: 0, words }).text];
        """,
    )
    texts = load("en")
    assert shown == [
        texts["ui.shapes.label.progress.hint"],
        texts["ui.shapes.picker.count_hint"],
        texts["ui.shapes.status.empty.in_progress"],
    ]


def test_the_box_screen_hands_its_words_to_the_parts_it_builds():
    # the wiring of the whole box screen, which does not run in Node
    for path, call in (
        (
            ("components", "review", "review-filter.js"),
            's.words(s.boxes ? "ui.review.segment_hint.labeled" : "ui.review.segment_hint.labeled_image")',
        ),
        (("components", "review", "review-filter.js"), "s.words(`ui.status.hint.${status}`)"),
    ):
        assert call in read_static("js", *path), call
    build = read_static("js", "components", "boxes", "box-build.js")
    assert "words: s.say" in build and "onChange: () => undefined,\n    words: s.say," in build
    layer = read_static("js", "components", "boxes", "box-error-layer.js")
    assert 'words("ui.labelerrors.hint"' in layer and "words(`ui.evaluate.errors.kind." in layer
    draw = read_static("js", "components", "draw-mode.js")
    assert "words: options.words ?? t" in draw and 'words("ui.draw.enter_hint")' in draw
    assert 'say("ui.draw.two_taps")' in read_box_screen()


@needs_node
def test_a_segmentation_type_says_shapes_where_boxes_says_boxes():
    expression = (
        '[shapeKey("ui.boxes.delete"), shapeKey("ui.boxes.count"), shapeKey("ui.boxes.redo"),'
        ' shapeKey("ui.close"), shapeKey("ui.draw.peek")]'
    )
    shown = node_json(MODULE, "shapeKey", expression)
    # without the texts loaded no key has a text: every key stays itself (the browser loads them)
    assert shown == ["ui.boxes.delete", "ui.boxes.count", "ui.boxes.redo", "ui.close", "ui.draw.peek"]
    loaded = dom_run(
        MODULE,
        english()
        + 'return ["ui.boxes.delete", "ui.boxes.count", "ui.close", "ui.draw.enter_hint"].map((key) => mod.shapeKey(key));',
    )
    # a key with only plural forms has a text too
    assert loaded == ["ui.shapes.delete", "ui.shapes.count", "ui.close", "ui.shapes.draw.enter_hint"]


@needs_node
def test_the_shapes_list_words_every_box_text_with_the_words_given():
    said, shown = dom_run(
        ("components", "shapes", "shape-list.js"),
        """
        const said = new Set();
        const words = (key) => { said.add(key); return key; };
        const noop = () => {};
        const list = mod.createShapeList({ classOf: () => ({ name: "crack", color: "#f00" }), describe: () => "", sizeOf: () => "1×1",
          onSelect: noop, onHover: noop, onDelete: noop, onPresent: noop, onDuplicate: noop, onFlag: noop, onVisibility: noop, words });
        list.update([{ id: "a", class_id: "c1" }], "a");
        const texts = [...list.element.descendants()].flatMap((node) => [node.getAttribute("aria-label"), node.title, ...node.childNodes.filter((c) => !(c instanceof Element)).map((c) => c.textContent)]);
        return [[...said], texts.filter(Boolean).map((text) => text.split(" ")[0])];
        """,
    )
    texts = load("en")
    shaped = {
        key
        for key in shown
        if key.startswith("ui.boxes.") and key.replace("ui.boxes.", "ui.shapes.", 1) in texts
    }
    assert shaped and shaped <= set(said)  # every text a segmentation type says otherwise


def test_every_shape_text_that_replaces_a_box_text_says_no_box():
    for language in ("en", "pt"):
        texts = load(language)
        for key, text in texts.items():
            box_key = key.replace("ui.shapes.", "ui.boxes.", 1)
            draw_key = (
                key.replace("ui.shapes.draw.", "ui.draw.", 1) if key.startswith("ui.shapes.draw.") else ""
            )
            if key.startswith("ui.shapes.") and (box_key in texts or draw_key in texts):
                assert "box" not in text.lower() and "caixa" not in text.lower(), key
