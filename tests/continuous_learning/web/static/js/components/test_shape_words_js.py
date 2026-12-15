import json

from tests.continuous_learning.web.page_helpers import needs_node, node_json, read_box_screen, read_static

from continuous_learning.web.pages import STATIC_DIR


def test_the_hints_of_the_label_screen_say_shapes_in_a_segmentation_type():
    # issue #1112: the hints outside `ui.boxes.*` that said "box" for a segmentation type
    words = read_static("js", "components", "shape-words.js")
    for hint in (
        "ui.label.progress.hint",
        "ui.picker.count_hint",
        "ui.review.segment_hint.labeled",
        "ui.status.hint.in_progress",
        "ui.status.empty.in_progress",
        "ui.labelerrors.hint",
        "ui.evaluate.errors.kind.extra",
    ):
        assert f'"{hint}"' in words
        for language in ("en", "pt"):
            texts = json.loads(
                (STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8")
            )
            shaped = texts["ui.shapes." + hint.removeprefix("ui.")]
            assert "box" not in shaped.lower() and "caixa" not in shaped.lower(), hint
            if hint != "ui.labelerrors.hint" or language == "pt":  # the en hint has no box word to replace
                assert "box" in texts[hint].lower() or "caixa" in texts[hint].lower(), hint
    for path, call in (
        (("components", "label-progress.js"), "words(hint)"),
        (
            ("components", "review-filter.js"),
            's.words(s.boxes ? "ui.review.segment_hint.labeled" : "ui.review.segment_hint.labeled_image")',
        ),
        (("components", "review-filter.js"), "s.words(`ui.status.hint.${status}`)"),
        (("components", "review-empty.js"), "words(`ui.status.empty.${status}`)"),
    ):
        assert call in read_static("js", *path), call
    assert "words: s.say" in read_static("js", "components", "boxes", "box-build.js")
    # the picker hands `words` on to its state, and the error layer words its hint and its summary
    picker = read_static("js", "components", "class-picker.js")
    assert "words = t," in picker and "onCreate, words, hint, describe" in picker
    layer = read_static("js", "components", "box-error-layer.js")
    assert 'words("ui.labelerrors.hint"' in layer and "words(`ui.evaluate.errors.kind." in layer
    assert "onChange: () => undefined,\n    words: s.say," in read_static(
        "js", "components", "boxes", "box-build.js"
    )


@needs_node
def test_a_segmentation_type_says_shapes_where_boxes_says_boxes():
    expression = (
        '[shapeKey("ui.boxes.delete"), shapeKey("ui.boxes.count"), shapeKey("ui.boxes.redo"),'
        ' shapeKey("ui.close"), shapeKey("ui.draw.peek")]'
    )
    shown = node_json(("components", "shape-words.js"), "shapeKey", expression)
    # without the texts loaded no key has a text: every key stays itself (the browser loads them)
    assert shown == ["ui.boxes.delete", "ui.boxes.count", "ui.boxes.redo", "ui.close", "ui.draw.peek"]
    words = read_static("js", "components", "shape-words.js")
    assert "hasText(other) || hasText(`${other}.other`)" in words
    for language in ("en", "pt"):
        texts = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8"))
        for key, text in texts.items():
            box_key = key.replace("ui.shapes.", "ui.boxes.", 1)
            draw_key = (
                key.replace("ui.shapes.draw.", "ui.draw.", 1) if key.startswith("ui.shapes.draw.") else ""
            )
            if key.startswith("ui.shapes.") and (box_key in texts or draw_key in texts):
                assert "box" not in text.lower() and "caixa" not in text.lower(), key
    draw = read_static("js", "components", "draw-mode.js")
    assert "words: options.words ?? t" in draw and 'words("ui.draw.enter_hint")' in draw
    assert 'say("ui.draw.two_taps")' in read_box_screen()
    shapes = read_static("js", "components", "shape-list.js")
    assert "words = t }" in shapes and 't("ui.boxes.' not in shapes
