import json

from tests.continuous_learning.web.page_helpers import needs_node, node_json, read_static

from continuous_learning.core.errors import texts
from continuous_learning.web.pages import STATIC_DIR


@needs_node
def test_a_gpu_only_family_stays_choosable_and_states_the_requirement_as_a_tag():
    family = "{status: 'not_available', devices: {cpu: 'no', cuda: 'good'}, licence: {}}"
    reason = node_json(("components", "model-picker.js"), "familyReason", f"familyReason({family}, null)")
    assert reason is None
    picker = read_static("js", "components", "model-picker.js")
    assert 'family.devices?.cpu === "no"' in picker and "ui.models.picker.requires_gpu" in picker


@needs_node
def test_a_network_row_gives_the_range_of_its_sizes_their_names_and_its_licence():
    expression = (
        "[networkFacts({variants: [{label: 'ViT-S/14', params_m: 22}, {label: 'ViT-B/14', params_m: 86}],"
        " licence: {code: 'Apache-2.0'}}), networkFacts({variants: [{label: 'Mean box', params_m: 0}], licence: {}})]"  # noqa: E501 (JavaScript)
    )
    both, empty = node_json(("components", "model-picker.js"), "networkFacts", expression)
    assert both.endswith("ViT-S/14, ViT-B/14 · Apache-2.0") and (
        "22" in both and "86" in both or "range" in both
    )
    assert empty == "Mean box"


@needs_node
def test_the_ways_filter_keeps_the_networks_of_one_way_and_the_radio_keys_go_round():
    names = "networksOfWay, radioMove"
    nets = "[{id: 'a', approach: 'memory'}, {id: 'b', approach: 'finetune'}, {id: 'c', approach: 'memory'}]"
    expression = (
        f"[networksOfWay({nets}, 'all').length,"
        f" networksOfWay({nets}, 'memory').map((n) => n.id), networksOfWay({nets}, 'finetune').map((n) => n.id),"  # noqa: E501 (JavaScript)
        " radioMove(5, 4, 'ArrowRight'), radioMove(5, 0, 'ArrowLeft'), radioMove(5, 2, 'End'), radioMove(5, 2, 'x')]"  # noqa: E501 (JavaScript)
    )
    every, memory, tune, wrap, back, end, other = node_json(
        ("components", "model-picker.js"), names, expression
    )
    assert (every, memory, tune) == (3, ["a", "c"], ["b"])
    assert (wrap, back, end, other) == (0, 4, 4, None)


@needs_node
def test_the_steps_are_family_size_and_parameters_for_every_type_and_a_size_is_titled_by_what_changes():
    names = "stepNumbers, splitSize"
    expression = (
        "[stepNumbers(), splitSize('SAM 2.1 Hiera-B+ + DINOv2 ViT-B/14'),"
        " splitSize('SAM 2.1 Hiera-T + DINOv2 ViT-S/14'), splitSize('ViT-S/14')]"
    )
    steps, plus, tiny, single = node_json(("components", "model-picker.js"), names, expression)
    assert steps == {"family": 1, "size": 2, "params": 3}
    assert plus == {"title": "Hiera-B+", "partner": "DINOv2 ViT-B/14"}
    assert tiny == {"title": "Hiera-T", "partner": "DINOv2 ViT-S/14"}
    assert single == {"title": "ViT-S/14", "partner": ""}
    picker = read_static("js", "components", "model-picker.js")
    assert "typeAfterKey" not in picker and "ui.models.step.type" not in picker and "onType" not in picker
    for language in ("en", "pt"):
        assert "ui.models.step.network" not in texts(language)
        assert "ui.models.train.run_empty_others.other" in texts(language)


@needs_node
def test_families_are_listed_with_the_ones_that_answer_at_once_first():
    families = (
        "[{id: 'b', approach: 'finetune'}, {id: 'a', approach: 'memory'}, {id: 'c', approach: 'memory'}]"
    )
    result = node_json(
        ("components", "model-picker.js"), "sortFamilies", f"sortFamilies({families}).map((item) => item.id)"
    )
    assert result == ["a", "c", "b"]


def test_the_train_cards_stay_choosable_with_no_examples_and_the_learn_card_says_it_once_at_the_footer():
    picker = read_static("js", "components", "model-picker.js")
    assert "readOnly && /^few_/.test(unavailable?.key" in picker
    assert "familyReason(item, s.state, true)" in picker
    css = read_static("css", "models.css")
    assert ".side-actions { display: grid; gap: var(--space-2); justify-items: stretch;" in css
    assert "padding: var(--space-3) var(--space-4)" in css[css.index(".pick-row {") :].splitlines()[0]


def test_a_family_card_has_two_badges_one_line_and_the_rest_behind_details():
    picker = read_static("js", "components", "model-picker.js")
    assert 'el("summary", { text: t("ui.models.picker.details") })' in picker
    assert "SPEED_" not in picker and "badge-brand" in picker
    assert "badge-ok" not in picker and "badge-warn" not in picker
    assert 'LINE_TEXT = { memory: "ui.models.picker.line.memory"' in picker


def test_the_final_detection_fixes_stay_in_the_scripts():
    """No literal null in a step, no masks option for boxes, never a version against itself."""
    picker = read_static("js", "components", "model-picker.js")
    assert "? [el(" in picker and "stepSize.replaceChildren(null" not in picker
    for name in ("task-dialogs.js", "folder-dialog.js"):
        assert "offerMasks" in read_static("js", "components", name)
    assert "SHAPE_TYPES.has(id)" in read_static("js", "shell", "types.js")
    compare = read_static("js", "components", "compare-panel.js")
    assert "function keepApart(s)" in compare and "option.disabled" in compare


def test_the_picker_line_of_a_family_that_compares_the_images_with_each_other_says_so():
    picker = read_static("js", "components", "model-picker.js")
    assert 'pool: "ui.models.picker.line.pool"' in picker and "properties?.closest_share" in picker
    for language in ("en", "pt"):
        words = json.loads(
            (STATIC_DIR.parent.parent / "i18n" / f"{language}.json").read_text(encoding="utf-8")
        )
        assert "{" not in words["ui.models.picker.line.pool"]
    assert (
        "sem rótulos"
        in json.loads((STATIC_DIR.parent.parent / "i18n" / "pt.json").read_text(encoding="utf-8"))[
            "ui.models.picker.line.pool"
        ]
    )


@needs_node
def test_the_picker_line_of_a_family_by_example_or_derived_says_boxes_or_masks_by_what_it_answers():
    cases = [
        ("matching", ["boxes"]),
        ("matching", ["region_probs"]),
        ("matching", ["instance_masks"]),
        ("derived", ["boxes"]),
        ("derived", ["instance_masks"]),
        ("memory", ["region_probs"]),
    ]
    families = [
        {"approach": approach, "produces": produces, "params": {"properties": {}}}
        for approach, produces in cases
    ]
    keys = node_json(("components", "model-picker.js"), "lineOf", f"{json.dumps(families)}.map(lineOf)")
    assert [key.removeprefix("ui.models.picker.line.") for key in keys] == [
        "matching",
        "matching_masks",
        "matching_masks",
        "derived",
        "derived_masks",
        "memory",
    ]


def test_the_picker_lines_by_example_or_derived_speak_of_boxes_or_of_masks():
    picker = read_static("js", "components", "model-picker.js")
    assert 'matching: "ui.models.picker.line.matching_masks"' in picker
    assert 'derived: "ui.models.picker.line.derived_masks"' in picker
    for language, box in (("pt", "caixas"), ("en", "boxes")):
        words = texts(language)
        assert box in words["ui.models.picker.line.matching"]
        assert "masks" not in words["ui.models.picker.line.matching"]
        assert "masks" in words["ui.models.picker.line.matching_masks"]
        assert "masks" in words["ui.models.picker.line.derived_masks"]
        assert "masks" not in words["ui.models.picker.line.derived"]


@needs_node
def test_reset_to_defaults_shows_only_when_the_choice_differs_and_says_it_restored_them():
    expression = (
        "[atDefaults({ variant: 'a', params: {} }, 'a'), atDefaults({ variant: 'b', params: {} }, 'a'),"
        " atDefaults({ variant: 'a', params: { k: 2 } }, 'a')]"
    )
    assert node_json(("components", "model-picker.js"), "atDefaults", expression) == [True, False, False]
    picker = read_static("js", "components", "model-picker.js")
    assert 'title: t("ui.models.picker.reset_help"), hidden: true, onclick: () => resetChoice(s)' in picker
    assert "onChange: () => formChanged(s)" in picker
    reset = picker[picker.index("function resetChoice(s) {") :]
    reset = reset[: reset.index("\n}")]
    assert "s.said.textContent = text" in reset and 'showToast(text, { kind: "ok" })' in reset
    assert texts("en")["ui.models.picker.reset"] == "Reset to defaults"
    assert texts("pt")["ui.models.picker.reset"] == "Restaurar padrões"


def test_the_steps_are_second_level_headings_right_under_the_page_title():
    picker = read_static("js", "components", "model-picker.js")
    assert 'el("h2", { class: "picker-heading"' in picker
    assert 'el("h3", { class: "picker-heading"' not in picker


@needs_node
def test_a_way_filter_keeps_the_chosen_family_only_while_it_shows_it_else_picks_one_it_shows():
    shown = "[{id: 'fine-a'}, {id: 'fine-b'}]"
    expression = (
        f"[familyAfterWay({shown}, 'fine-b', null), familyAfterWay({shown}, 'memory-a', {{id: 'fine-b'}}),"
        f" familyAfterWay({shown}, 'memory-a', null), familyAfterWay([], 'memory-a', null)]"
    )
    kept, recommended, first, none = node_json(
        ("components", "model-picker.js"), "familyAfterWay", expression
    )
    assert (kept, recommended, first, none) == ("fine-b", "fine-b", "fine-a", None)


def test_the_families_of_boxes_and_shapes_are_one_list_without_backbone_groups():
    picker = read_static("js", "components", "model-picker.js")
    assert "const objects = BOX_TYPES.has(options.type) || SHAPE_TYPES.has(options.type);" in picker
    assert "grouped: !objects && shouldGroup(list)" in picker
