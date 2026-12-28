# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node, node_json

MODULE = ("components", "compare-verdict.js")

DRAW = """
const side = (model, extra) => ({ model, ...extra });
const read = (node) => ({
  cls: node.className,
  strip: node.querySelector(".compare-strip").getAttribute("data-verdict"),
  help: node.querySelector(".compare-help")?.textContent ?? null,
  difference: node.querySelector(".compare-difference strong")?.textContent ?? null,
  tiles: node.querySelectorAll(".metric-label").map((label) => label.textContent),
  captions: node.querySelectorAll("caption").map((caption) => caption.textContent),
  rows: node.querySelectorAll("tbody tr").map((row) => row.querySelector("td, th").textContent),
  open: node.querySelector("details.run-params")?.open ?? null,
  links: node.querySelectorAll(".compare-help a").length,
});
const anomaly = (verdict) => ({
  primary: "auroc", verdict, a: side(1, { auroc: 0.8 }), b: side(2, { auroc: 0.9 }), n: 40, groups: 30, floor: 10,
  difference: verdict === "not_enough_data" ? null : { value: 0.1, low: 0.02, high: 0.18 },
  sides: [{ side: "normal", n: 30 }, { side: "abnormal", n: 4 }],
});
const classes = (verdict) => ({
  primary: "macro_f1", verdict, a: side(1, { macro_f1: null, accuracy: null }), b: side(2, { macro_f1: null, accuracy: null }),
  n: 12, groups: 12, floor: 10, difference: null, classes: [{ class: "c1", n: 12 }],
});
"""


@needs_node
def test_compare_of_the_anomaly_type_draws_the_image_auroc_and_the_two_sides():
    shown = dom_run(MODULE, DRAW + "return read(mod.drawVerdict(anomaly('better'), [], [], []));")
    assert shown["strip"] == "better"
    assert shown["difference"] == "ui.models.compare.difference_auroc"
    assert shown["tiles"][:2] == ["m1 · ui.models.compare.auroc", "m2 · ui.models.compare.auroc"]
    assert shown["captions"] == ["ui.models.compare.sides"]
    assert shown["rows"] == ["ui.models.compare.side_normal", "ui.models.compare.side_abnormal"]


@needs_node
def test_a_comparison_with_no_verdict_shows_one_empty_state_as_wide_as_the_row():
    shown = dom_run(
        MODULE,
        DRAW
        + """
        return [read(mod.drawVerdict(anomaly("not_enough_data"), [], [], [])),
          read(mod.drawVerdict(classes("not_enough_data"), [], [], [{ id: "c1", name: "Cat" }]))];
        """,
    )
    anomaly, classes = shown
    assert anomaly["help"].startswith("ui.models.compare.help.not_enough_sides")
    assert classes["help"].startswith("ui.models.compare.help.not_enough_data")
    for drawn in shown:
        assert drawn["cls"] == "compare-result" and drawn["strip"] == "not_enough_data"
        assert drawn["links"] == 1 and drawn["open"] is True and drawn["tiles"] == []


@needs_node
def test_a_comparison_of_classes_names_its_table_for_a_screen_reader():
    shown = dom_run(
        MODULE,
        DRAW
        + "return read(mod.drawVerdict(classes('no_clear_difference'), [], [], [{ id: 'c1', name: 'Cat' }]));",
    )
    assert shown["captions"] == ["ui.models.compare.classes"]
    assert shown["rows"] == ["Cat"]
    assert shown["help"] == "ui.models.compare.help.no_clear_difference"


@needs_node
def test_two_versions_with_the_same_answers_say_so_instead_of_asking_for_images():
    shown = dom_run(
        MODULE,
        DRAW
        + "return read(mod.drawVerdict({ ...classes('no_clear_difference'), same_answers: true }, [], [], []));",
    )
    assert shown["strip"] == "no_clear_difference"
    assert shown["help"] == "ui.models.compare.help.same_answers"


@needs_node
def test_compare_draws_segmentation_versions_by_mask_map50_and_miou():
    shown = dom_run(
        MODULE,
        DRAW
        + """
        const boxes = (primary, field) => ({
          primary, verdict: "better", a: side(1, { [field]: 0.4 }), b: side(2, { [field]: 0.5 }), floor: 5,
          n: { images: 20, instances: 50, pixels: 900 }, groups: 18, difference: { value: 0.1, low: 0.01, high: 0.2 },
          classes: [], groups_computed: true,
        });
        return ["mask_map50", "miou"].map((primary) => {
          const node = mod.drawVerdict(boxes(primary, primary === "miou" ? "miou" : "map50"), [], [], [], "p1");
          return { cls: node.className, tiles: read(node).tiles, bar: node.querySelector("figcaption").textContent };
        });
        """,
    )
    masks, regions = shown
    assert masks["cls"] == regions["cls"] == "compare-result compare-boxes"
    assert masks["tiles"][0] == "m1 · ui.models.compare.metric_mask_ap"
    assert regions["tiles"][0] == "m1 · ui.models.compare.metric_miou"
    assert (masks["bar"], regions["bar"]) == (
        "ui.models.compare.difference_masks",
        "ui.models.compare.difference_miou",
    )


@needs_node
def test_the_mcnemar_line_says_it_confirms_the_verdict_only_when_it_does():
    cases = [
        ("worse", 3, 11, 0.0574),  # 2·P(X ≤ 3 | n = 14, ½): above 0.05, so not a confirmation
        ("worse", 2, 12, 0.0129),
        ("better", 2, 12, 0.0129),  # significant, but it favours the other version
        ("better", 12, 2, 0.0129),
        ("no_clear_difference", 5, 6, 1.0),
        ("no_clear_difference", 2, 12, 0.0129),
    ]
    calls = ", ".join(
        f"mcnemarKey('{verdict}', {{ b_only: {b}, a_only: {a}, p_value: {p} }})" for verdict, b, a, p in cases
    )
    keys = node_json(MODULE, "mcnemarKey", f"[{calls}]")
    assert [key.removeprefix("ui.models.compare.mcnemar_") for key in keys] == [
        "not_confirmed",
        "agrees",
        "not_confirmed",
        "agrees",
        "none",
        "only_test",
    ]


@needs_node
def test_compare_never_counts_groups_when_the_near_duplicate_groups_were_not_computed():
    shown = dom_run(
        MODULE,
        DRAW
        + """
        const regions = (computed, groups) => ({
          primary: "miou", verdict: "better", a: side(1, { miou: 0.4 }), b: side(2, { miou: 0.5 }), floor: 5,
          n: { images: 31, instances: 0, pixels: 900 }, groups, difference: { value: 0.1, low: 0.01, high: 0.2 },
          classes: [], groups_computed: computed,
        });
        const note = (computed, groups) => mod.drawVerdict(regions(computed, groups), [], [], [], "p1").querySelectorAll(".metric-note").map((n) => n.textContent);
        return { off: note(false, 31), on: note(true, 24), alone: note(true, 31) };
        """,
    )
    assert any("ui.models.compare.groups_each_image" in text for text in shown["off"])
    assert not any(text.endswith("ui.models.compare.groups") for text in shown["off"])
    assert any(text.endswith("ui.models.compare.groups") for text in shown["on"])
    # computed, but no image has a near duplicate: no count that reads as if groups were found
    assert any("ui.models.compare.groups_all_alone" in text for text in shown["alone"])
    assert not any(text.endswith("ui.models.compare.groups") for text in shown["alone"])


@needs_node
def test_a_multi_label_pair_shows_plain_scores_and_says_what_counts_as_right():
    shown = dom_run(
        MODULE,
        DRAW
        + """
        const pair = { ...classes("better"), multi_label: true, difference: { value: 0.1, low: 0.02, high: 0.2 },
          a: side(1, { macro_f1: 0.7, micro_f1: 0.75, subset_accuracy: 0.5 }),
          b: side(2, { macro_f1: 0.8, micro_f1: null, subset_accuracy: 0.6 }) };
        const node = mod.drawVerdict(pair, [], [], []);
        return { ...read(node), values: node.querySelectorAll(".metric-value").map((v) => v.textContent),
          notes: node.querySelectorAll("p.muted").map((p) => p.textContent) };
        """,
    )
    assert shown["strip"] == "better" and shown["values"][:2] == ["0.70", "0.80"]
    assert "ui.models.compare.multi_note" in shown["notes"]
