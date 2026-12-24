# ruff: noqa: E501 (lines of JavaScript)
import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import STATIC_DIR, needs_node, node_json, read_static

from continuous_learning.core.errors import texts

MODULE = ("components", "model-picker.js")
TYPES_URL = json.dumps(STATIC_DIR.joinpath("js", "shell", "types.js").as_uri())
TASKS_URL = json.dumps(STATIC_DIR.joinpath("js", "components", "task-dialogs.js").as_uri())

PICKER = """
const setAttribute = Element.prototype.setAttribute;
Element.prototype.setAttribute = function (name, value) {
  setAttribute.call(this, name, value);
  if (name === "value") this.value = String(value);  // a field built with a value shows it, as in a browser
};
const toasts = document.createElement("div");
toasts.id = "toasts";
document.body.append(toasts);
const fam = (id, group, functionality = "classification") => ({ id, group, functionality, approach: "memory", installed: true, licence: "MIT",
  variants: [{ id: "s", label: "ViT-S/14" }, { id: "b", label: "ViT-B/14" }], defaults: { cpu: { variant: "s", params: { k: 3 } } },
  params: { properties: { k: { type: "integer", default: 3, minimum: 1, maximum: 9 } } } });
const changes = [];
const build = (type, families) => mod.createModelPicker({ type, families, state: null, kind: "cpu", onChange: () => changes.push(type) });
const headings = (picker) => [...picker.element.querySelectorAll(".picker-heading")].map((h) => [h.localName, h.textContent]);
"""


@needs_node
def test_the_ways_filter_keeps_the_networks_of_one_way_and_the_radio_keys_go_round():
    names = "networksOfWay, radioMove"
    nets = "[{id: 'a', approach: 'memory'}, {id: 'b', approach: 'finetune'}, {id: 'c', approach: 'memory'}]"
    expression = (
        f"[networksOfWay({nets}, 'all').length,"
        f" networksOfWay({nets}, 'memory').map((n) => n.id), networksOfWay({nets}, 'finetune').map((n) => n.id),"  # noqa: E501 (JavaScript)
        " radioMove(5, 4, 'ArrowRight'), radioMove(5, 0, 'ArrowLeft'), radioMove(5, 2, 'End'), radioMove(5, 2, 'x')]"  # noqa: E501 (JavaScript)
    )
    every, memory, tune, wrap, back, end, other = node_json(MODULE, names, expression)
    assert (every, memory, tune) == (3, ["a", "c"], ["b"])
    assert (wrap, back, end, other) == (0, 4, 4, None)


@needs_node
def test_the_steps_are_family_size_and_parameters_for_every_type_and_a_size_is_titled_by_what_changes():
    names = "stepNumbers, splitSize"
    expression = (
        "[stepNumbers(), splitSize('SAM 2.1 Hiera-B+ + DINOv2 ViT-B/14'),"
        " splitSize('SAM 2.1 Hiera-T + DINOv2 ViT-S/14'), splitSize('ViT-S/14')]"
    )
    steps, plus, tiny, single = node_json(MODULE, names, expression)
    assert steps == {"family": 1, "size": 2, "params": 3}
    assert plus == {"title": "Hiera-B+", "partner": "DINOv2 ViT-B/14"}
    assert tiny == {"title": "Hiera-T", "partner": "DINOv2 ViT-S/14"}
    assert single == {"title": "ViT-S/14", "partner": ""}
    for language in ("en", "pt"):
        assert "ui.models.step.network" not in texts(language)
        assert "ui.models.train.run_empty_others.other" in texts(language)


@needs_node
def test_the_steps_are_numbered_second_level_headings_and_an_empty_step_writes_no_null():
    shown = dom_run(
        MODULE,
        PICKER
        + """
        const picker = build("classification", [fam("a", "dino"), fam("b", "clip")]);
        const empty = build("detection", []);
        const { offersMasks } = await import("""
        + TYPES_URL
        + ");\nconst { addFilesDialog } = await import("
        + TASKS_URL
        + """);
        const dialog = (masks) => {
          addFilesDialog({ projectId: "p1", tasks: [], count: 1, onStart() {}, masks });
          const found = document.querySelector("dialog #add-masks") !== null;
          document.querySelector("dialog").close();
          document.querySelector("dialog")?.remove();
          return found;
        };
        return { steps: headings(picker), empty: [headings(empty).length, empty.element.textContent.includes("null")],
          masks: [offersMasks({ type: "detection" }), offersMasks({ type: "segmentation" }), offersMasks({ type: "x", typeList: [{ id: "anomaly" }] })],
          asked: [dialog(true), dialog(false)] };
        """,
    )
    assert shown["steps"] == [
        ["h2", "1ui.models.step.family"],
        ["h2", "2ui.models.step.size"],
        ["h2", "3ui.models.step.params"],
    ]
    assert shown["empty"] == [3, False]
    assert shown["masks"] == [False, True, True]
    assert shown["asked"] == [True, False]


def test_the_folder_dialog_and_the_compare_panel_keep_their_detection_fixes():
    """No masks option for boxes in the folder dialog, never a version against itself."""
    assert "offerMasks" in read_static("js", "components", "folder-dialog.js")
    compare = read_static("js", "components", "compare-panel.js")
    assert "function keepApart(s)" in compare and "option.disabled" in compare


@needs_node
def test_every_radio_of_the_picker_is_named_by_a_label_that_exists_and_none_is_only_aria_disabled():
    shown = dom_run(
        MODULE,
        PICKER
        + """
        const picker = build("classification", [fam("a", "dino"), fam("b", "clip")]);
        document.body.append(picker.element);
        const radios = [...picker.element.querySelectorAll("input[type=radio]")];
        return { count: radios.length,
          named: radios.map((radio) => picker.element.querySelector(`#${radio.getAttribute("aria-labelledby")}`) !== null),
          aria: picker.element.querySelectorAll("[aria-disabled]").length };
        """,
    )
    assert shown["count"] == 4  # two families and the two sizes of the first
    assert shown["named"] == [True] * 4 and shown["aria"] == 0


@needs_node
def test_reset_to_defaults_shows_only_when_the_choice_differs_and_says_it_restored_them():
    expression = (
        "[atDefaults({ variant: 'a', params: {} }, 'a'), atDefaults({ variant: 'b', params: {} }, 'a'),"
        " atDefaults({ variant: 'a', params: { k: 2 } }, 'a')]"
    )
    assert node_json(MODULE, "atDefaults", expression) == [True, False, False]
    shown = dom_run(
        MODULE,
        PICKER
        + """
        const picker = build("classification", [fam("a", "dino"), fam("b", "clip")]);
        document.body.append(picker.element);
        const reset = [...picker.element.querySelectorAll("button")].find((b) => b.textContent === "ui.models.picker.reset");
        const out = { first: reset.hidden };
        const big = picker.element.querySelector("#pick-size-b");
        big.checked = true;
        big.dispatchEvent(new Event("change"));
        out.sized = [reset.hidden, picker.choice().variant, reset.title];
        reset.click();
        out.reset = [reset.hidden, picker.choice().variant, picker.element.querySelector(".picker-top .sr-only").textContent,
          document.body.textContent.includes("ui.models.picker.reset_done")];
        const k = picker.element.querySelector("#param-a-k");
        k.value = "5";
        k.dispatchEvent(new Event("input"));
        out.param = [reset.hidden, picker.choice().params, changes.length];
        return out;
        """,
    )
    assert shown["first"] is True
    assert shown["sized"] == [False, "b", "ui.models.picker.reset_help"]
    assert shown["reset"] == [True, "s", "ui.models.picker.reset_done", True]
    assert shown["param"] == [False, {"k": 5}, 3]
    assert texts("en")["ui.models.picker.reset"] == "Reset to defaults"
    assert texts("pt")["ui.models.picker.reset"] == "Restaurar padrões"


@needs_node
def test_a_way_filter_keeps_the_chosen_family_only_while_it_shows_it_else_picks_one_it_shows():
    shown = "[{id: 'fine-a'}, {id: 'fine-b'}]"
    expression = (
        f"[familyAfterWay({shown}, 'fine-b', null), familyAfterWay({shown}, 'memory-a', {{id: 'fine-b'}}),"
        f" familyAfterWay({shown}, 'memory-a', null), familyAfterWay([], 'memory-a', null)]"
    )
    kept, recommended, first, none = node_json(MODULE, "familyAfterWay", expression)
    assert (kept, recommended, first, none) == ("fine-b", "fine-b", "fine-a", None)


@needs_node
def test_the_families_of_boxes_and_shapes_are_one_list_without_backbone_groups():
    shown = dom_run(
        MODULE,
        PICKER
        + """
        const six = (type) => ["dino", "dino", "dino", "clip", "clip", "clip"].map((group, n) => fam(`f${n}`, group, type));
        const rows = (type) => build(type, six(type)).element.querySelectorAll('[name="pick-family"]').length;
        return ["classification", "detection", "segmentation"].map(rows);
        """,
    )
    assert shown == [3, 6, 6]


@needs_node
def test_a_family_with_one_way_and_no_network_has_a_size_step_of_one_line():
    shown = dom_run(
        MODULE,
        PICKER
        + """
        const derived = { ...fam("det-derived-regions", null, "detection"), approach: "derived", variants: [{ id: "components", label: "Connected components", params_m: 0 }], defaults: { cpu: { variant: "components", params: {} } }, params: { properties: {} } };
        const picker = build("detection", [derived]);
        const text = picker.element.textContent;
        return [text.includes("ui.models.picker.size_none"), text.includes("ui.models.picker.size_hint"), text.includes("ui.models.picker.size_params"), picker.element.querySelectorAll("input[name=pick-size]").length];
        """,
    )
    assert shown == [True, False, False, 0]


@needs_node
def test_the_parameters_of_an_earlier_run_are_put_back_in_the_form_of_the_network_the_query_names():
    shown = dom_run(
        MODULE,
        PICKER
        + """
const families = [fam("one", "g"), fam("two", "g")];
const make = (network) => mod.createModelPicker({ type: "classification", families, state: null, kind: "cpu", onChange: () => {}, query: { network }, params: { k: 7 } });
return [make("two").choice().params, make("").choice().params];
""",
    )
    assert shown == [{"k": 7}, {}]
