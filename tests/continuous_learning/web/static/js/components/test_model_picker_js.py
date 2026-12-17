from tests.continuous_learning.web.page_helpers import needs_node, node_json, read_static

from continuous_learning.core.errors import texts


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


def test_the_final_detection_fixes_stay_in_the_scripts():
    """No literal null in a step, no masks option for boxes, never a version against itself."""
    picker = read_static("js", "components", "model-picker.js")
    assert "? [el(" in picker and "stepSize.replaceChildren(null" not in picker
    for name in ("task-dialogs.js", "folder-dialog.js"):
        assert "offerMasks" in read_static("js", "components", name)
    assert "SHAPE_TYPES.has(id)" in read_static("js", "shell", "types.js")
    compare = read_static("js", "components", "compare-panel.js")
    assert "function keepApart(s)" in compare and "option.disabled" in compare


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
