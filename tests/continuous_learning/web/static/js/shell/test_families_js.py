import json
import re
from pathlib import Path

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import NETWORKS, STATIC_DIR, needs_node, node_json

import continuous_learning

PACKAGE = Path(continuous_learning.__file__).parent


@needs_node
def test_a_training_is_started_with_only_the_parameters_the_person_changed():
    names = "changedParams, defaultsFor"
    expression = (
        "[changedParams({epochs: 12, rotations: true, seed: 0}, {epochs: 12, rotations: false, seed: 0}),"
        " defaultsFor({variants: [{id: 'a'}, {id: 'b'}], defaults: {cpu: {variant: 'a', params: {epochs: 12}},"  # noqa: E501 (JavaScript)
        " cuda: {variant: 'b', params: {epochs: 30}}}}, 'cuda')]"
    )
    changed, defaults = node_json(("shell", "families.js"), names, expression)
    assert changed == {"rotations": True}
    assert defaults == {"variant": "b", "params": {"epochs": 30}}


@needs_node
def test_a_family_says_why_it_cannot_be_used_and_the_test_family_is_never_offered():
    names = "unavailableReason, offered, classesWith"
    base = (
        "{id: 'x', functionality: 'classification', needs: {min_per_class: 4}, extra: 'ml',"
        " missing: ['torch'], licence: {code: 'Apache-2.0'}}"
    )
    expression = (
        f"[unavailableReason({{...{base}, status: 'needs_extra'}}, null),"
        f" unavailableReason({{...{base}, status: 'not_available'}}, null),"
        f" unavailableReason({{...{base}, status: 'licence_gate'}}, null),"
        f" unavailableReason({{...{base}, status: 'installed'}},"
        f" {{per_class: {{a: 20, b: 3}}, class_names: {{a: 'Rose', b: 'Daisy'}}}}),"
        f" unavailableReason({{...{base}, status: 'installed'}}, {{per_class: {{a: 20, b: 4}}}}),"
        " offered([{id: 'fake-memory', functionality: 'classification'},"
        " {id: 'cls-a', functionality: 'classification'}, {id: 'det-a', functionality: 'detection'}],"
        " 'classification').map((item) => item.id),"
        " classesWith({a: 5, b: 1, c: 5}, 5)]"
    )
    result = node_json(("shell", "families.js"), names, expression)
    assert result[0]["key"] == "needs_extra" and result[1] is None
    assert [item["key"] for item in result[2:4]] == ["licence", "few_examples"]
    assert result[0]["params"] == {"extra": "ml", "name": "ml", "missing": "torch"}
    assert result[3]["params"] == {"per_class": 4, "minimum": 2, "names": "Daisy"}
    assert result[4] is None
    assert result[5] == ["cls-a"] and result[6] == 2


@needs_node
def test_with_one_class_only_the_reason_asks_for_another_class_and_names_every_short_class():
    names = "unavailableReason, shortClassNames"
    family = "{status: 'installed', needs: {min_per_class: 3}, licence: {code: 'MIT'}}"
    expression = (
        f"[unavailableReason({family}, {{per_class: {{a: 9}}}}),"
        f" unavailableReason({family}, {{per_class: {{a: 9, b: 0, c: 2}},"
        f" class_names: {{b: 'Tulip'}}, min_classes: 3}}),"
        " shortClassNames({per_class: {a: 9, b: 1}, class_names: {a: 'Rose'}}, 3)]"
    )
    result = node_json(("shell", "families.js"), names, expression)
    assert (result[0]["key"], result[0]["params"]["names"]) == ("few_classes", "")
    found = result[1]
    assert (found["key"], found["params"]["names"], found["params"]["minimum"]) == (
        "few_examples",
        "Tulip and c",
        3,
    )
    assert result[2] == ["b"]


@needs_node
def test_the_test_families_are_offered_only_in_test_mode_and_boxes_say_how_many_a_class_has():
    names = "visibleFamilies, offered, unavailableReason, licenceChips"
    catalogue = "[{id: 'fake-detect', functionality: 'detection'}, {id: 'det-a', functionality: 'detection'}]"
    detector = "{id: 'd', status: 'installed', needs: {min_per_class: 30}, licence: {code: 'MIT'}}"
    expression = (
        f"[offered(visibleFamilies({{families: {catalogue}}}), 'detection').map((item) => item.id),"
        f" offered(visibleFamilies({{families: {catalogue}, test_families: true}}), 'detection').map((item) => item.id),"  # noqa: E501 (JavaScript)
        f" unavailableReason({detector}, {{unit: 'boxes', min_classes: 1, per_class: {{a: 12, b: 3}}}}),"
        f" unavailableReason({detector}, {{unit: 'boxes', min_classes: 1, per_class: {{a: 30, b: 3}}}}),"
        " unavailableReason({status: 'installed', licence: {verified: false}}, null),"
        " licenceChips({licence: {code: 'Apache-2.0', kind: 'permissive'}}).map((chip) => chip.key),"
        " licenceChips({licence: {code: 'X', gated: true, research_only: true, verified: false}})"
        ".map((c) => c.key)"
        "]"
    )
    hidden, shown, few, enough, unverified, permissive, gated = node_json(
        ("shell", "families.js"), names, expression
    )
    assert hidden == ["det-a"] and shown == ["fake-detect", "det-a"]
    assert few == {"key": "few_boxes", "params": {"per_class": 30, "have": 12}} and enough is None
    assert unverified["key"] == "not_verified"
    assert permissive == ["permissive"] and gated == ["gated", "research_only", "not_verified"]


@needs_node
def test_the_weights_licence_is_given_only_when_it_differs_from_the_code_licence():
    # FROST and INSID3 showed Apache-2.0 alone, their weights are under the DINOv3 licence
    expression = (
        "[licenceParts({licence: {code: 'Apache-2.0', weights: 'dinov3-license'}}),"
        " licenceParts({licence: {code: 'MIT', weights: 'MIT'}}), licenceParts({}),"
        " licenceParts({licence: {code: 'Apache-2.0', weights: 'none'}})]"
    )
    frost, same, none, derived = node_json(("shell", "families.js"), "licenceParts", expression)
    assert frost == {"code": "Apache-2.0", "weights": "dinov3-license"}
    assert same == {"code": "MIT", "weights": None} and none == {"code": "", "weights": None}
    assert derived == {"code": "Apache-2.0", "weights": None}


@needs_node
def test_networks_are_grouped_only_when_there_are_enough_of_them_in_enough_groups():
    names = "shouldGroup, groupNetworks"
    five = "['dino', 'dino', 'clip', 'clip', 'cnn'].map((g, i) => net(`n${i}`, g))"
    six = "['dino', 'dino', 'clip', 'clip', 'cnn', 'cnn'].map((g, i) => net(`n${i}`, g))"
    one = "['dino', 'dino', 'dino', 'dino', 'dino', 'dino'].map((g, i) => net(`n${i}`, g))"
    lone = "['dino', 'dino', 'dino', 'dino', 'clip', 'cnn'].map((g, i) => net(`n${i}`, g))"
    many = "Array.from({length: 15}, (_, i) => net(`n${i}`, ['dino', 'clip', 'cnn', 'domain'][i % 4]))"
    expression = (
        f"(() => {{ {NETWORKS} return [shouldGroup({five}), shouldGroup({six}), shouldGroup({one}),"
        f" shouldGroup({lone}), shouldGroup({many}),"
        f" groupNetworks([net('a', 'cnn'), net('b', undefined), net('c', 'dino')], (n) => (n.id === 'c' ? 'no' : null))"  # noqa: E501 (JavaScript)
        ".map((g) => [g.id, g.networks.length, g.usable])]; })()"
    )
    five_, six_, one_, lone_, many_, groups = node_json(("shell", "families.js"), names, expression)
    assert (five_, six_, one_, lone_, many_) == (False, True, False, False, True)
    assert groups == [["dino", 1, 0], ["cnn", 1, 1], ["other", 1, 1]]


@needs_node
def test_the_recommended_network_and_the_order_of_the_rows():
    names = "recommendedNetwork, orderNetworks"
    networks = (
        "[net('tune', 'dino', 'finetune'), net('mem', 'dino'), net('rec', 'clip', 'memory', {recommended_for: ['cpu']}),"  # noqa: E501 (JavaScript)
        " net('bio', 'domain'), net('off', 'dino')]"
    )
    reason = "(n) => (n.id === 'off' ? 'no' : null)"
    expression = (
        f"(() => {{ {NETWORKS} const all = {networks}; return ["
        f"recommendedNetwork(all, {reason}, 'cpu').id, recommendedNetwork(all, {reason}, 'cuda').id,"
        f" recommendedNetwork([net('bio', 'domain')], () => null, 'cpu').id,"
        f" recommendedNetwork(all, () => 'no', 'cpu'), orderNetworks(all, {reason}, 'cpu').map((n) => n.id)]; }})()"  # noqa: E501 (JavaScript)
    )
    cpu, cuda, domain, none, order = node_json(("shell", "families.js"), names, expression)
    assert (cpu, cuda, domain, none) == ("rec", "mem", "bio", None)
    assert order == ["rec", "mem", "bio", "tune", "off"]


@needs_node
def test_the_choice_of_the_picker_goes_in_the_address_without_values_it_cannot_use():
    names = "readChoice, writeChoice"
    networks = "[net('cls-memory-dinov2', 'dino'), net('cls-memory-timm', 'cnn')]"
    expression = (
        f"(() => {{ {NETWORKS} const all = {networks}; return ["
        " readChoice({family: 'dino', network: 'cls-memory-dinov2', size: 's'}, all),"
        " readChoice({family: 'nope', network: 'missing', size: 'x'}, all),"
        " readChoice({family: 'dino', network: 'cls-memory-timm', size: 'huge'}, all),"
        " writeChoice({group: 'dino', network: 'cls-memory-dinov2', size: null})]; })()"
    )
    good, bad, mixed, written = node_json(("shell", "families.js"), names, expression)
    assert good == {"group": "dino", "network": "cls-memory-dinov2", "size": "s"}
    assert bad == {"group": None, "network": None, "size": None}
    assert mixed == {"group": "cnn", "network": "cls-memory-timm", "size": None}
    assert written == {"family": "dino", "network": "cls-memory-dinov2"}


@needs_node
def test_the_label_of_a_size_comes_from_the_catalogue():
    families = "[{id: 'a', variants: [{id: 'x', label: 'SAM 2.1 Hiera-T'}]}]"
    expression = (
        f"[variantLabel({families}, 'a', 'x'), variantLabel({families}, 'a', 'y'),"
        f" variantLabel({families}, 'b', 'x')]"
    )
    assert node_json(("shell", "families.js"), "variantLabel", expression) == ["SAM 2.1 Hiera-T", "", ""]


@needs_node
def test_parameters_are_checked_against_their_schema_before_a_request_is_sent():
    spec = "{type: 'integer', minimum: 1, maximum: 200}"
    expression = (
        f"[paramProblem({spec}, '12'), paramProblem({spec}, '0'), paramProblem({spec}, '201'),"
        f" paramProblem({spec}, '1.5'), paramProblem({spec}, ''),"
        " paramProblem({type: 'integer', enum: [224, 448]}, '448'),"
        " paramProblem({type: 'integer', enum: [224, 448]}, '300'), paramProblem({type: 'boolean'}, false),"
        f" typedValue({spec}, '12'), typedValue({{type: 'boolean'}}, 1), typedValue({{type: 'string'}}, 'light')]"  # noqa: E501 (JavaScript)
    )
    result = node_json(("shell", "families.js"), "paramProblem, typedValue", expression)
    codes = [item["code"] if item else None for item in result[:8]]
    assert codes == [None, "min", "max", "whole", "required", None, "choice", None]
    assert result[8:] == [12, True, "light"]


@needs_node
def test_the_time_left_comes_from_the_epochs_done_and_never_before_the_first():
    names = "secondsLeft, bestEpoch"
    started = "2026-01-01T10:00:00+00:00"
    now = "Date.parse('2026-01-01T10:01:00+00:00')"
    expression = (
        f"[secondsLeft({{started: '{started}', history: [], params: {{epochs: 10}}}}, {now}),"
        f" secondsLeft({{started: '{started}', history: [{{epoch: 1}}, {{epoch: 2}}], params: {{epochs: 10}}}}, {now}),"  # noqa: E501 (JavaScript)
        f" secondsLeft({{started: '{started}', history: [{{epoch: 1}}], epochs: 1}}, {now}),"
        " bestEpoch([{epoch: 1, val_macro_f1: 0.5}, {epoch: 2, val_macro_f1: 0.8},"
        " {epoch: 3, val_macro_f1: 0.7}]), bestEpoch([])]"
    )
    first, second, last, best, none = node_json(("shell", "families.js"), names, expression)
    assert first is None and last is None  # no epoch yet, or no epoch left
    assert second == 240  # 30 s per epoch, 8 epochs left
    assert best == 2 and none is None


@needs_node
def test_a_kind_with_no_learning_family_yet_is_not_learnable_so_the_route_is_not_called():
    families = "[{id: 'knn', functionality: 'classification'}, {id: 'fake-x', functionality: 'detection'}]"
    expression = (
        f"[learnsKind({families}, 'classification'), learnsKind({families}, 'detection'),"
        f" learnsKind({families}, 'anomaly')]"
    )
    assert node_json(("shell", "families.js"), "learnsKind", expression) == [True, False, False]


@needs_node
def test_the_families_answer_is_read_through_its_families_list_so_the_header_gets_the_reason():
    answer = "{families: [{id: 'knn', functionality: 'classification'}], damaged: []}"
    expression = (
        f"[learnsKind({answer}.families, 'classification'), learnsKind({answer}.families, 'detection')]"
    )
    assert node_json(("shell", "families.js"), "learnsKind", expression) == [True, False]


@needs_node
def test_a_family_that_learns_in_a_worker_uses_the_training_job_and_its_run_card():
    expression = (
        '[runsAsTraining({approach: "finetune", operations: {}}),'
        ' runsAsTraining({approach: "matching", operations: {fit: {where: "worker"}}}),'
        ' runsAsTraining({approach: "memory", operations: {fit: {where: "core"}}}), runsAsTraining(null),'
        ' runsAsTraining({functionality: "anomaly", approach: "normal_only",'
        ' operations: {fit: {where: "worker"}}})]'
    )
    found = node_json(("shell", "families.js"), "runsAsTraining", expression)
    assert found == [True, True, False, False, False]


@needs_node
def test_a_choice_of_a_family_shows_the_text_its_manifest_gives_it():
    spec = "{enum: [4, 8], 'x-enum-labels': {'4': {pt: 'quatro', en: 'four'}}}"
    own = "{enum: ['auto'], 'x-enum-labels': {auto: {en: 'Ridge'}}}"
    expression = (
        f"[optionLabel({spec}, 4), optionLabel({spec}, 8), optionLabel({{enum: ['a']}}, 'a'),"
        f" optionLabel({{enum: ['auto']}}, 'auto'), optionLabel({own}, 'auto')]"
    )
    labels = node_json(("shell", "families.js"), "optionLabel", expression)
    assert labels == ["four", "8", "a", "ui.models.param.auto", "Ridge"]


@needs_node
def test_a_fraction_of_a_choice_is_written_as_the_language_writes_it_and_a_whole_number_is_left_alone():
    shown = dom_run(
        ("shell", "families.js"),
        f"""
        const i18n = await import({json.dumps((STATIC_DIR / "js" / "shell" / "i18n.js").as_uri())});
        globalThis.fetch = async () => ({{ ok: true, status: 200, json: async () => ({{}}) }});
        const spec = {{ enum: [0.3, 1024] }};
        await i18n.setLanguage("pt", false);
        return [mod.optionLabel(spec, 0.3), mod.optionLabel(spec, 1024)];
        """,
    )
    assert shown == ["0,3", "1024"]


@needs_node
def test_a_recorded_variant_is_found_by_its_backbone_and_the_size_is_written_once():
    family = (
        "{variants: [{id: 'convnext-t', label: 'ConvNeXt-T', component_variant: 'convnext:tiny'}, {id: 'b'}]}"
    )
    expression = (
        f"[findVariant({family}, 'tiny')?.id, findVariant({family}, 'b')?.id, findVariant({family}, 'x'),"
        " findVariant(undefined, 'b'), nameWithSize('DINOv2 memory', 'ViT-S/14'),"
        " nameWithSize('DINOv2 ViT-B/14 fine-tuning', 'ViT-B/14'), nameWithSize('Memory', '')]"
    )
    found = node_json(("shell", "families.js"), "findVariant, nameWithSize", expression)
    assert found[:2] == ["convnext-t", "b"] and found[2:4] == [None, None]
    assert found[4:] == ["DINOv2 memory · ViT-S/14", "DINOv2 ViT-B/14 fine-tuning", "Memory"]


@needs_node
def test_a_parameter_is_in_use_only_when_every_value_it_needs_is_chosen():
    spec = "{'x-only-with': {method: 'last_blocks'}}"
    expression = (
        f"[paramInUse({spec}, {{method: 'lora'}}), paramInUse({spec}, {{method: 'last_blocks'}}),"
        " paramInUse({}, {})]"
    )
    assert node_json(("shell", "families.js"), "paramInUse", expression) == [False, True, True]


def test_every_english_licence_phrase_is_in_the_catalogue_and_has_a_text_in_both_languages():
    source = (STATIC_DIR / "js" / "shell" / "families.js").read_text(encoding="utf-8")
    phrases = dict(re.findall(r'\["([^"]+)", "(\w+)"\],', source))
    texts = {
        lang: json.loads((PACKAGE / "i18n" / f"{lang}.json").read_text(encoding="utf-8"))
        for lang in ("en", "pt")
    }
    for phrase, key in phrases.items():
        assert texts["en"][f"ui.models.licence.text.{key}"] == phrase
        assert texts["pt"][f"ui.models.licence.text.{key}"] != phrase
    manifests = " ".join(path.read_text(encoding="utf-8") for path in (PACKAGE / "ml").rglob("*.json"))
    assert [phrase for phrase in phrases if phrase not in manifests] == []


@needs_node
def test_the_best_epoch_breaks_a_tie_by_the_lower_validation_loss():
    rows = (
        "[{epoch: 1, val_macro_f1: 1, val_loss: 0.6}, {epoch: 2, val_macro_f1: 1, val_loss: 0.3},"
        " {epoch: 3, val_macro_f1: 1, val_loss: 0.4}, {epoch: 4, val_macro_f1: 0.5, val_loss: 0.1}]"
    )
    plain = "[{epoch: 1, val_miou: 0.5}, {epoch: 2, val_miou: 0.5}]"  # no loss: the earlier epoch stays
    overlap = "[{epoch: 1, val_map50: 1, val_iou: 0.2}, {epoch: 2, val_map50: 1, val_iou: 0.6}]"
    certain = "[{epoch: 1, val_miou: 0, val_certainty: 0.7}, {epoch: 2, val_miou: 0, val_certainty: 0.4}]"
    expression = (
        f"[bestEpoch({rows}), bestEpoch({plain}, 'val_miou'), bestEpoch({overlap}, 'val_map50'),"
        f" bestEpoch({certain}, 'val_miou')]"
    )
    assert node_json(("shell", "families.js"), "bestEpoch", expression) == [2, 1, 2, 1]
