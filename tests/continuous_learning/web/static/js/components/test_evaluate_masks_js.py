import json

from tests.continuous_learning.web.page_helpers import needs_node, node_json, read_static

from continuous_learning.web.pages import STATIC_DIR


def test_evaluate_of_regions_does_not_ask_to_keep_images_when_some_are_kept_but_not_scored():
    masks = read_static("js", "components", "evaluate-masks.js")
    assert "isUnscored(measure)" in masks and "ui.evaluate.mask.unscored" in masks
    assert "ui.models.maskrun.unscored" in read_static("js", "components", "run-detail.js")
    assert "ui.evaluate.mask.model_unscored" in read_static("js", "pages", "evaluate.js")


def test_the_measure_of_a_segmentation_version_offers_to_measure_again_when_the_reference_changed():
    masks = read_static("js", "components", "evaluate-masks.js")
    assert "referenceLeft(measure, reference)" in masks and "ui.evaluate.box.measure_again" in masks
    page = read_static("js", "pages", "evaluate.js")
    assert page.count("measureAgain({ base: data.base") == 2 and "reference: data.reference?.total" in page


@needs_node
def test_the_table_per_class_of_a_segmentation_version_has_no_words_of_boxes():
    regions, masks = node_json(
        ("components", "evaluate-masks.js"), "classWords", "[classWords(true), classWords(false)]"
    )
    assert regions == {
        "caption": "ui.evaluate.mask.classes_caption_regions",
        "short": "ui.evaluate.mask.row_short_regions",
    }
    assert masks["caption"] == "ui.evaluate.mask.classes_caption_masks"
    texts = {
        language: json.loads(
            (STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8")
        )
        for language in ("en", "pt")
    }
    assert "boxes" not in texts["en"]["ui.evaluate.mask.row_short_masks"]
    assert "AP50" not in texts["en"]["ui.evaluate.mask.classes_caption_regions"]
    assert "boxes" not in texts["en"]["ui.evaluate.mask.classes_caption_masks"]
    assert "ui.evaluate.box.classes_caption" not in read_static("js", "components", "evaluate-masks.js")
    assert "ui.evaluate.box.row_short" not in read_static("js", "components", "evaluate-masks.js")


@needs_node
def test_the_overlay_of_regions_hatches_the_differences_in_two_tones_and_tints_the_matches():
    colours = "{suggest: [200, 0, 0], reference: [0, 200, 0], companion: [0, 0, 0]}"
    cases = (
        (1, 0, 0),
        (2, 0, 0),
        (2, 2, 0),
        (2, 5, 0),
        (3, 0, 0),
        (3, 3, 0),
        (3, 5, 0),
        (4, 5, 5),
        (0, 0, 0),
    )
    calls = [f"overlayPixel({code}, {x}, {y}, {colours})" for code, x, y in cases]
    pixels = f"Array.from(overlayPixels(new Uint8ClampedArray([1,0,0,255, 0,0,0,255]), 2, 1, {colours}))"
    expression = f"[{', '.join(calls)}, isRegions({{output: 'region_probs'}}), isRegions({{}}), {pixels}]"
    *shown, regions, objects, tinted = node_json(
        ("components", "evaluate-masks.js"), "overlayPixel, overlayPixels, isRegions", expression
    )
    match, extra, extra_companion, extra_gap, missed, missed_companion, missed_gap, wrong, none = shown
    assert match == [0, 200, 0, 56] and wrong == [200, 0, 0, 110] and none == [0, 0, 0, 0]
    # a hatch is the coloured line, its black companion, then the gap
    assert extra == [200, 0, 0, 235] and extra_companion == [0, 0, 0, 235] and extra_gap == [0, 0, 0, 0]
    assert missed == [0, 200, 0, 235] and missed_companion == [0, 0, 0, 235] and missed_gap == [0, 0, 0, 0]
    assert (regions, objects) == (True, False)
    assert tinted == [0, 200, 0, 56, 0, 0, 0, 0]


def test_the_mask_view_loads_the_8_bit_view_of_each_image():
    view = read_static("js", "components", "evaluate-masks.js")
    assert "/view`" in view and "/file`" not in view
