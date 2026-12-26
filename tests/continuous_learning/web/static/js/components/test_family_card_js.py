# ruff: noqa: E501 (lines of JavaScript)
import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node, node_json

from continuous_learning.core.errors import texts

MODULE = ("components", "family-card.js")

CARD = """
const card = (item, state = null, reason = null) => {
  const body = mod.familyBody({ state, kind: "cpu" }, { id: "f", name: "F", summary: "S", produces: ["boxes"], ...item }, reason);
  return {
    nameId: body.querySelector(".pick-name").getAttribute("id"),
    badges: body.querySelector(".picker-badges").children.map((badge) => ({ cls: badge.className, text: badge.textContent })),
    summary: body.querySelector("summary").textContent,
    lines: body.querySelectorAll(".pick-text, .pick-meta").map((line) => line.textContent),
    reason: body.querySelector(".pick-reason")?.textContent ?? null,
  };
};
"""


@needs_node
def test_a_gpu_only_family_stays_choosable_and_states_the_requirement_as_a_tag():
    shown = dom_run(
        MODULE,
        CARD
        + """
        const family = { status: "not_available", devices: { cpu: "no", cuda: "good" }, licence: {} };
        return { reason: mod.familyReason(family, null), card: card(family) };
        """,
    )
    assert shown["reason"] is None
    assert shown["card"]["badges"] == [{"cls": "badge", "text": "ui.models.picker.requires_gpu"}]
    assert shown["card"]["reason"] is None


@needs_node
def test_the_train_cards_stay_choosable_with_no_examples_and_the_learn_card_says_it_once_at_the_footer():
    shown = dom_run(
        MODULE,
        """
        const state = { per_class: { a: 0, b: 0 }, min_classes: 2 };
        const family = { needs: { min_per_class: 5 }, licence: {} };
        return [mod.familyReason(family, state, true), mod.familyReason(family, state)];
        """,
    )
    assert shown == [None, "ui.models.reason.few_examples"]


@needs_node
def test_a_family_card_has_two_badges_one_line_and_the_rest_behind_details():
    shown = dom_run(
        MODULE,
        CARD
        + """
        return card({ approach: "memory", recommended_for: ["cpu"], devices: { cpu: "no" }, maturity: "proven", licence: { code: "MIT" } });
        """,
    )
    assert shown["nameId"] == "pick-family-f-name"
    assert [badge["cls"] for badge in shown["badges"]] == ["badge badge-brand", "badge"]
    assert shown["badges"][0]["text"] == "ui.models.picker.recommended"
    assert shown["summary"] == "ui.models.picker.details"
    assert shown["lines"][0] == "ui.models.picker.line.memory"
    assert shown["lines"][1] == "MIT · ui.models.maturity.proven"


@needs_node
def test_a_network_row_gives_the_range_of_its_sizes_their_names_and_its_licence():
    expression = (
        "[networkFacts({variants: [{label: 'ViT-S/14', params_m: 22}, {label: 'ViT-B/14', params_m: 86}],"
        " licence: {code: 'Apache-2.0'}}), networkFacts({variants: [{label: 'Mean box', params_m: 0}], licence: {}})]"
    )
    both, empty = node_json(MODULE, "networkFacts", expression)
    assert both.endswith("ViT-S/14, ViT-B/14 · Apache-2.0") and (
        "22" in both and "86" in both or "range" in both
    )
    assert empty == "Mean box"


@needs_node
def test_families_are_listed_with_the_ones_that_answer_at_once_first():
    families = (
        "[{id: 'b', approach: 'finetune'}, {id: 'a', approach: 'memory'}, {id: 'c', approach: 'memory'}]"
    )
    result = node_json(MODULE, "sortFamilies", f"sortFamilies({families}).map((item) => item.id)")
    assert result == ["a", "c", "b"]


@needs_node
def test_the_picker_line_of_a_family_that_compares_the_images_with_each_other_says_so():
    family = {"approach": "memory", "params": {"properties": {"closest_share": {}, "steps": {}}}}
    assert node_json(MODULE, "lineOf", f"lineOf({json.dumps(family)})") == "ui.models.picker.line.pool"
    for language in ("en", "pt"):
        assert "{" not in texts(language)["ui.models.picker.line.pool"]
    assert "sem rótulos" in texts("pt")["ui.models.picker.line.pool"]


@needs_node
def test_the_picker_line_of_a_family_by_example_or_derived_says_boxes_or_masks_by_what_it_answers():
    cases = [
        ("matching", ["boxes"]),
        ("matching", ["region_probs"]),
        ("matching", ["instance_masks"]),
        ("derived", ["boxes"]),
        ("derived", ["instance_masks"]),
        ("memory", ["class_scores"]),
        ("memory", ["region_probs"]),
        ("finetune", ["boxes"]),
    ]
    families = [
        {"approach": approach, "produces": produces, "params": {"properties": {}}}
        for approach, produces in cases
    ]
    families.append({"approach": "memory", "params": {"properties": {"steps": {}}}})
    keys = node_json(MODULE, "lineOf", f"{json.dumps(families)}.map(lineOf)")
    assert [key.removeprefix("ui.models.picker.line.") for key in keys] == [
        "matching",
        "matching_masks",
        "matching_masks",
        "derived",
        "derived_masks",
        "memory",
        "matching_masks",
        "finetune",
        "trains",
    ]


def test_the_picker_lines_by_example_or_derived_speak_of_boxes_or_of_masks():
    for language, box, mask in (("pt", "caixas", "máscaras"), ("en", "boxes", "masks")):
        words = texts(language)
        assert box in words["ui.models.picker.line.matching"]
        assert mask not in words["ui.models.picker.line.matching"]
        assert mask in words["ui.models.picker.line.matching_masks"]
        assert mask in words["ui.models.picker.line.derived_masks"]
        assert mask not in words["ui.models.picker.line.derived"]


def test_a_family_that_trains_a_small_network_never_says_it_adjusts_the_image_model():
    for language, frozen in (("en", "stays as it is"), ("pt", "continua como está")):
        assert frozen in texts(language)["ui.models.picker.line.trains"]
