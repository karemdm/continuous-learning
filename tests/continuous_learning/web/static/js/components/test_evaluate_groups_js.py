# ruff: noqa: E501 (lines of JavaScript)
import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import (
    STATIC_DIR,
    needs_node,
    node_json,
    node_run,
    read_static,
)

from continuous_learning.core.errors import texts

MODULE = ("components", "evaluate-groups.js")
IDS_URL = json.dumps(STATIC_DIR.joinpath("js", "components", "ids-chip.js").as_uri())


@needs_node
def test_the_groups_of_evaluate_name_each_group_note_the_floor_and_link_the_errors_of_a_worse_group():
    names = "groupingsOf, groupName, noteKey, errorsHref, cutsText, shareText, groupsErrorText"
    ids = ", ".join(f"'i{n:03d}'" for n in range(520))
    expression = (
        "[groupingsOf('classification'), groupingsOf('anomaly'), groupingsOf('detection'),"
        " groupingsOf('segmentation'), groupName('night', 'tag'), groupName(null, 'tag'),"
        " groupName('', 'batch'),"
        " groupName('small', 'size'), noteKey({status: 'not_enough_data'}, 'macro_f1'),"
        " noteKey({status: 'not_enough_data'}, 'auroc'), noteKey({status: 'none'}, 'map50'),"
        " noteKey({status: 'measured', much_worse: true}, 'map50'), noteKey({status: 'measured'}, 'map50'),"
        " errorsHref('p0001', {error_ids: ['i001', 'i002']}), errorsHref('p0001', {error_ids: []}),"
        f" errorsHref('p0001', {{error_ids: [{ids}]}}).split(',').length, shareText(0.0033), shareText(0.03),"
        " groupsErrorText({code: 'groups_not_available', params: {reason: 'output'}}),"
        " groupsErrorText({code: 'groups_not_available', params: {reason: 'answers_not_kept'}})]"
    )
    found = node_json(MODULE, names, expression)
    cls, anomaly, boxes, masks, tag, untagged, no_batch, small = found[:8]
    short, side, nothing, worse, plain = found[8:13]
    assert cls == anomaly == ["tag", "batch"] and boxes == masks == ["tag", "batch", "size"]
    assert tag == "night" and untagged.endswith("groups.untagged") and no_batch.endswith("groups.no_batch")
    assert small.endswith("groups.size.small")
    assert short == "ui.evaluate.groups.short" and side == "ui.evaluate.groups.short_side"
    assert nothing == "ui.evaluate.groups.nothing" and worse == "ui.evaluate.groups.much_worse"
    assert plain is None
    href, none, capped, small_cut, large_cut, regions, answers = found[13:]
    assert href == "#/p/p0001/data?ids=i001,i002" and none is None and capped == 500  # the most Data takes
    assert (small_cut, large_cut) == ("0.33%", "3%")
    assert regions.endswith("unavailable.output") and answers.endswith("unavailable.answers")
    for language in ("en", "pt"):
        words = texts(language)
        assert "{floor}" in words["ui.evaluate.groups.short"]
        assert "{rest}" in words["ui.evaluate.groups.worse"]
        assert words["ui.evaluate.groups.by.tag"] == "Tag"
    assert texts("pt")["ui.evaluate.groups.by.batch"] == "Batch de importação"


@needs_node
def test_the_link_to_the_errors_of_a_group_gives_the_data_page_the_ids_to_filter():
    found = node_run(
        MODULE,
        """
        const chips = await import("""
        + IDS_URL
        + """);
        const href = mod.errorsHref("p0001", { error_ids: ["i001", "i002", "i001"] });
        const ids = chips.idsFromRoute(href);
        return [ids, chips.idsQuery(ids)];
        """,
    )
    assert found == [["i001", "i002"], {"ids": "i001,i002"}]


def test_evaluate_shows_the_groups_under_the_measure_and_the_grid_filters_by_the_ids():
    page = read_static("js", "pages", "evaluate.js")
    assert "groups.element" in page and "showGroups(groups, card)" in page and "groups.cache.clear()" in page
    build = read_static("js", "components", "data", "data-build.js")
    # a link with ids or a region filters the first page of the grid too
    assert "...idsQuery(s.ids, s.region) }" in build


@needs_node
def test_a_group_says_when_the_whole_measure_is_short_and_when_its_number_is_a_recall():
    expression = (
        "[noteKey({status: 'not_enough_data', reason: 'whole'}, 'macro_f1'),"
        " groupValueText(undefined, undefined), groupValueText({value: 0.5, low: 0.4, high: 0.6}, 'recall'),"
        " groupValueText({value: 0.5, low: 0.4, high: 0.6}, undefined)]"
    )
    whole, dash, recall, plain = node_json(MODULE, "noteKey, groupValueText", expression)
    assert whole == "ui.evaluate.groups.short_whole" and dash == "–"
    assert recall.startswith(plain) and recall != plain


def test_the_by_group_heading_opens_with_one_plain_sentence():
    for language, start in (
        ("en", "The same measure, split by the groups chosen in Group by."),
        ("pt", "A mesma medida, separada pelos grupos escolhidos em Agrupar por."),
    ):
        intro = texts(language)["ui.evaluate.groups.intro"]
        assert intro.startswith(start) and intro.count(".") == 2


@needs_node
def test_the_group_by_buttons_are_hidden_while_the_version_cannot_be_split_by_group():
    shown = dom_run(
        MODULE,
        """
        globalThis.fetch = async () => ({ ok: false, status: 422, headers: new Headers(), json: async () => ({ code: "groups_not_available", params: { reason: "output" } }) });
        const s = mod.createGroups({ id: "p1", type: "segmentation" }, "/api/projects/p1/types/segmentation");
        const picker = s.element.querySelector(".segmented").parentElement;
        mod.showGroups(s, { number: 6, output: "region_probs", measure: { status: "measured" } });
        const upfront = picker.hidden;
        mod.showGroups(s, { number: 5, output: "instance_masks", measure: { status: "measured" } });
        for (let i = 0; i < 10; i += 1) await tick();
        return [upfront, picker.hidden, s.body.textContent];
        """,
    )
    assert shown == [True, True, "ui.evaluate.groups.unavailable.output"]


@needs_node
def test_a_version_whose_measure_has_no_number_waits_in_one_line_without_buttons_or_a_request():
    shown = dom_run(
        MODULE,
        """
        let asked = 0;
        globalThis.fetch = async (url) => { asked += String(url).includes("/groups") ? 1 : 0; return { ok: true, status: 200, headers: new Headers(), json: async () => ({}) }; };
        const s = mod.createGroups({ id: "p1", type: "anomaly" }, "/api/projects/p1/types/anomaly");
        const picker = s.element.querySelector(".segmented").parentElement;
        mod.showGroups(s, { number: 1, output: "anomaly", measure: { status: "not_enough_data" } });
        for (let i = 0; i < 10; i += 1) await tick();
        const short = [picker.hidden, s.body.textContent];
        mod.showGroups(s, { number: 2, output: "anomaly" });
        return [...short, s.body.textContent, asked];
        """,
    )
    assert shown == [True, "ui.evaluate.waits_for_measure", "ui.evaluate.groups.not_measured", 0]


@needs_node
def test_a_group_with_one_side_only_says_so_instead_of_the_floor_per_side():
    found = node_json(
        MODULE,
        "noteKey",
        "[noteKey({status: 'not_enough_data', one_side: true}, 'auroc'),"
        " noteKey({status: 'not_enough_data', one_side: false}, 'auroc'),"
        " noteKey({status: 'measured', vs_normal: true}, 'auroc')]",
    )
    assert found == ["ui.evaluate.groups.one_side", "ui.evaluate.groups.short_side", None]


@needs_node
def test_a_group_of_defect_images_only_says_under_its_name_that_it_is_ranked_against_every_normal_image():
    shown = dom_run(
        MODULE,
        "return [mod.sideLine({ vs_normal: true })?.textContent, mod.sideLine({ status: 'measured' })];",
    )
    assert shown == ["ui.evaluate.groups.vs_normal", None]


@needs_node
def test_tag_is_offered_only_in_a_project_whose_images_have_tags():
    shown = dom_run(
        MODULE,
        """
        const offered = async (tags) => {
          globalThis.fetch = async () => ({ ok: true, status: 200, headers: new Headers(), json: async () => ({ tags }) });
          const s = mod.createGroups({ id: "p1", type: "classification" }, "/api/projects/p1/types/classification");
          for (let i = 0; i < 10; i += 1) await tick();
          const row = s.element.querySelector(".segmented");
          return [row.querySelectorAll("button").map((button) => button.dataset.by), row.hidden === true];
        };
        return [await offered([]), await offered([{ name: "day", images: 3 }])];
        """,
    )
    assert shown == [
        [["batch"], True],
        [["tag", "batch"], False],
    ]  # one grouping is plain text, not a selector


@needs_node
def test_a_table_of_one_class_groups_says_once_that_each_number_is_a_recall():
    shown = dom_run(
        MODULE,
        """
        const row = (group, value_of) => ({ group, n: 12, images: 12, status: "measured", much_worse: false, value_of, macro_f1: { value: 1, low: 0.8, high: 1 } });
        const text = (groups) => mod.drawGroups({ by: "batch", metric: "macro_f1", unit: "images", measured: 24, floor: 10, groups }, "p1").map((node) => node.textContent).join("|");
        const each = text([row("a", "recall"), row("b", "recall")]);
        const mixed = text([row("a", "recall"), row("ab")]);
        const count = (all, key) => all.split(key).length - 1;
        return [count(each, "ui.evaluate.groups.one_class_all"), count(each, "ui.evaluate.groups.one_class"), count(mixed, "ui.evaluate.groups.one_class_all"), count(mixed, "ui.evaluate.groups.one_class"), each.includes("ui.evaluate.recall"), mixed.includes("ui.evaluate.recall")];
        """,
    )
    assert shown == [1, 1, 0, 1, True, False]  # the line and Recall, or the word in the one-class cell


@needs_node
def test_a_single_group_of_every_measured_image_says_there_is_no_rest_to_compare_it_with():
    shown = dom_run(
        MODULE,
        """
        const row = (group, images) => ({ group, n: 24, images, status: "measured", much_worse: false, map50: { value: 0.7, low: 0.5, high: 0.9 } });
        const text = (groups) => mod.drawGroups({ by: "batch", metric: "map50", unit: "objects", measured: 20, floor: 10, groups }, "p1").map((node) => node.textContent).join("|");
        const lines = [text([row("images", 20)]), text([row("a", 12), row("b", 8)])];
        return lines.map((line) => [line.includes("ui.evaluate.groups.one_group"), line.includes("ui.evaluate.groups.none_worse")]);
        """,
    )
    assert shown == [[True, False], [False, True]]


@needs_node
def test_groups_that_are_the_classes_again_say_so_in_one_line_without_a_table():
    shown = dom_run(
        MODULE,
        """
        const row = (group) => ({ group, n: 12, images: 12, status: "measured", much_worse: false, value_of: "recall", macro_f1: { value: 1, low: 0.8, high: 1 } });
        const nodes = mod.drawGroups({ by: "batch", metric: "macro_f1", unit: "images", measured: 24, floor: 10, same_as_classes: true, groups: [row("a"), row("b")] }, "p1");
        const text = nodes.map((node) => node.textContent).join("|");
        return [nodes.length, text.includes("ui.evaluate.groups.same_as_classes"), nodes.some((node) => node.querySelector?.("table")), text.includes("none_worse")];
        """,
    )
    assert shown == [2, True, False, False]  # n and the one line: no table, no verdict
