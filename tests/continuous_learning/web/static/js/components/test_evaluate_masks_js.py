# ruff: noqa: E501 (lines of JavaScript)
import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node, node_json, read_static

from continuous_learning.web.pages import STATIC_DIR

MODULE = ("components", "evaluate-masks.js")

SETUP = """
const asked = [];
globalThis.fetch = async (url) => {
  asked.push(String(url));
  return { ok: true, status: 200, headers: new Headers(), json: async () => ({ images: [{ image_id: "i1", iou: 0.4 }] }) };
};
const estimate = { value: 0.5, low: 0.4, high: 0.6 };
const MEASURE = {
  status: "measured", output: "instance_masks", floor: 5, n: { images: 10, instances: 30 }, subset: { total: 10, used: 10 },
  map50: estimate, recall: estimate, classes: [{ class: "c1", images: 10, instances: 30, enough: true, ap50: estimate, recall: estimate }],
};
const CLASSES = [{ id: "c1", name: "Cat", color: "#ff0000" }];
"""


@needs_node
def test_evaluate_of_regions_does_not_ask_to_keep_images_when_some_are_kept_but_not_scored():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const drawn = mod.drawMaskMeasure({ number: 2, measure: { status: "none", n: { images: 6 } } }, [], { base: "/api/b", dataHref: "#/data" });
        const empty = mod.drawMaskMeasure({ number: 2, measure: { status: "none", n: { images: 0 } } }, [], { base: "/api/b", dataHref: "#/data" });
        return [drawn.textContent, drawn.querySelectorAll("a").length, empty.querySelector("a").textContent];
        """,
    )
    assert shown == ["ui.evaluate.mask.unscored", 0, "ui.models.boxrun.reserve"]


def test_the_version_line_and_the_subtitle_of_an_unscored_measure_say_so():
    assert "ui.models.maskrun.unscored" in read_static("js", "components", "run-detail.js")
    assert "ui.evaluate.mask.model_unscored" in read_static("js", "pages", "evaluate.js")


@needs_node
def test_the_measure_of_a_segmentation_version_offers_to_measure_again_when_the_reference_changed():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        let again = 0;
        const draw = (reference) => mod.drawMaskMeasure({ number: 2, measure: MEASURE }, CLASSES, { base: "/api/b", dataHref: "#/data", reference, onMeasure: () => { again += 1; } });
        const changed = draw(8);
        changed.querySelector(".notice button").click();
        return [changed.querySelector(".notice p").textContent, changed.querySelector(".notice button").textContent, again, draw(10).querySelectorAll(".notice").length];
        """,
    )
    assert shown == ["ui.evaluate.box.changed", "ui.evaluate.box.measure_again", 1, 0]


@needs_node
def test_the_table_per_class_of_a_segmentation_version_has_no_words_of_boxes():
    regions, masks = node_json(MODULE, "classWords", "[classWords(true), classWords(false)]")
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
    captions = dom_run(
        MODULE,
        SETUP
        + """
        const drawn = mod.drawMaskMeasure({ number: 2, measure: MEASURE }, CLASSES, { base: "/api/b", dataHref: "#/data", reference: 10 });
        const ranges = drawn.querySelectorAll(".box-tile .metric-range").map((range) => range.textContent);
        const bars = drawn.querySelectorAll(".box-tile").filter((tile) => tile.querySelector(".interval-bar") !== null).length;
        return [drawn.querySelectorAll("caption").map((caption) => caption.textContent), [...new Set(ranges)], bars === ranges.length && bars > 0];
        """,
    )
    assert captions == [["ui.evaluate.mask.classes_caption_masks"], ["ui.models.measure.interval"], True]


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
    *shown, regions, objects, tinted = node_json(MODULE, "overlayPixel, overlayPixels, isRegions", expression)
    match, extra, extra_companion, extra_gap, missed, missed_companion, missed_gap, wrong, none = shown
    assert match == [0, 200, 0, 56] and wrong == [200, 0, 0, 110] and none == [0, 0, 0, 0]
    # a hatch is the coloured line, its black companion, then the gap
    assert extra == [200, 0, 0, 235] and extra_companion == [0, 0, 0, 235] and extra_gap == [0, 0, 0, 0]
    assert missed == [0, 200, 0, 235] and missed_companion == [0, 0, 0, 235] and missed_gap == [0, 0, 0, 0]
    assert (regions, objects) == (True, False)
    assert tinted == [0, 200, 0, 56, 0, 0, 0, 0]


@needs_node
def test_the_mask_view_loads_the_8_bit_view_of_each_image():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const drawn = mod.drawMaskMeasure({ number: 2, measure: MEASURE }, CLASSES, { base: "/api/b", dataHref: "#/data", reference: 10 });
        await tick();
        await tick();
        drawn.querySelector(".errors-thumb").click();
        return { asked, shown: drawn.querySelector(".mask-stage img").src };
        """,
    )
    assert shown["asked"] == ["/api/b/models/2/measure/images?limit=12"]
    assert shown["shown"] == "/api/images/i1/view"


@needs_node
def test_masks_from_boxes_say_why_images_kept_to_measure_have_no_answer():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const measure = { ...MEASURE, without_answer: 24 };
        const draw = (source) => mod.drawMaskMeasure({ number: 3, measure, source }, CLASSES, { base: "/api/b", dataHref: "#/data", reference: 10 }).textContent;
        return [draw({ type: "detection", version: 2 }), draw(undefined)];
        """,
    )
    assert "ui.evaluate.mask.without_answer_derived" in shown[0]
    assert "ui.evaluate.mask.without_answer_derived" not in shown[1]


@needs_node
def test_the_measure_of_separate_masks_warns_of_a_small_sample_and_of_an_incomplete_reference():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const draw = (measure) => mod.drawMaskMeasure({ number: 3, measure }, CLASSES, { base: "/api/b", dataHref: "#/data", reference: 10 }).textContent;
        const few = draw({ ...MEASURE, small_sample: true, complete: { images: 4, of: 10 } });
        const solid = draw({ ...MEASURE, small_sample: false, complete: { images: 10, of: 10 } });
        const regions = draw({ ...MEASURE, output: "region_probs", small_sample: true });
        return [few, solid, regions];
        """,
    )
    few, solid, regions = shown
    assert (
        "ui.evaluate.mask.few" in few
        and "ui.evaluate.box.complete.some" in few
        and "ui.evaluate.mask.incomplete" in few
    )
    assert "ui.evaluate.mask.few" not in solid and "ui.evaluate.box.complete.all" in solid
    assert "ui.evaluate.mask.incomplete" not in solid
    assert "ui.evaluate.mask.few" not in regions and "ui.evaluate.box.complete" not in regions
    assert "ui.evaluate.mask.gloss" in solid and "ui.evaluate.region.gloss" in regions
    assert "ui.evaluate.region.gloss" not in solid and "ui.evaluate.mask.gloss" not in regions
