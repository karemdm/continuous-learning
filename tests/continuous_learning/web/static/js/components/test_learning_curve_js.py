# ruff: noqa: E501 (lines of JavaScript)
import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import STATIC_DIR, needs_node, node_json

MODULE = ("components", "learning-curve.js")
MEASURE_URL = json.dumps(STATIC_DIR.joinpath("js", "components", "evaluate-measure.js").as_uri())
CURVE_POINTS = """
const points = [
  { number: 1, family: "f", familyName: "F", x: 5, value: 0.5, low: 0.4, high: 0.6, basis: "40:0", n: 40 },
  { number: 2, family: "f", familyName: "F", x: 10, value: 0.6, low: 0.5, high: 0.7, basis: "40:0", n: 40 },
  { number: 3, family: "f", familyName: "F", x: 15, value: 0.7, low: 0.6, high: 0.8, basis: "36:4", n: 36 },
  { number: 4, family: "f", familyName: "F", x: 20, value: 0.8, low: 0.7, high: 0.9, basis: "stale:4", stale: true, n: 40 },
];
const drawn = mod.drawLearningCurve(points);
const toggle = drawn.querySelector(".chart-table-toggle");
const table = drawn.querySelector(".chart-table");
"""


@needs_node
def test_the_learning_curve_has_a_table_for_the_same_numbers():
    shown = dom_run(
        MODULE,
        CURVE_POINTS
        + """
        const before = [toggle.textContent, table.hidden, toggle.getAttribute("aria-expanded")];
        toggle.click();
        const other = mod.drawLearningCurve(points).querySelector(".chart-table-toggle");
        return { before, after: [toggle.textContent, table.hidden, toggle.getAttribute("aria-expanded")],
          named: [toggle.getAttribute("aria-label"), toggle.getAttribute("aria-controls") === table.id, other.getAttribute("aria-controls") !== table.id],
          rows: [...table.querySelectorAll("tbody tr")].map((row) => row.querySelector("td").textContent) };
        """,
    )
    assert shown["before"] == ["ui.models.chart.table", True, "false"]
    assert shown["after"] == ["ui.models.chart.hide_table", False, "true"]
    # the name ends with the chart (two toggles of a page differ) and the button points at its own table
    assert shown["named"] == ["ui.models.chart.hide_table: ui.evaluate.curve.title", True, True]
    assert shown["rows"] == ["m1", "m2", "m3", "m4"]


@needs_node
def test_the_confusion_matrix_is_a_table_with_named_rows_and_an_old_version_says_it_kept_none():
    shown = dom_run(
        MODULE,
        "const measures = await import("
        + MEASURE_URL
        + """);
        const range = { value: 0.8, low: 0.7, high: 0.9 };
        const classes = [{ id: "a", name: "A", color: "#ff0000" }, { id: "b", name: "B", color: "#00ff00" }];
        const measure = { status: "measured", n: 10, macro_f1: range, accuracy: range, balanced_accuracy: range,
          classes: [{ class: "a", n: 5, enough: true }, { class: "b", n: 5, enough: true }] };
        const draw = (confusion) => measures.drawMeasure({ measure: { ...measure, confusion } }, classes, { mode: "counts" }, () => {});
        const kept = draw({ classes: ["a", "b"], counts: [[4, 1], [0, 5]] }).querySelector("table.matrix");
        const old = draw(undefined);
        return { rows: kept.querySelectorAll('tbody th[scope="row"]').length,
          missing: old.textContent.includes("ui.evaluate.matrix.missing"), matrix: old.querySelector("table.matrix") };
        """,
    )
    assert shown == {"rows": 2, "missing": True, "matrix": None}


@needs_node
def test_the_curve_layout_puts_more_examples_to_the_right_and_a_single_point_in_the_middle():
    points = "[{x: 20, value: 0.4, low: 0.3, high: 0.5}, {x: 60, value: 0.6, low: 0.5, high: 0.7}]"
    box = "{width: 560, height: 220, left: 40, right: 16, top: 12, bottom: 30}"
    expression = (
        f"[curveLayout({points}, {box}), curveLayout([{{x: 5, value: 0.5, low: 0.4, high: 0.6}}], {box})]"  # noqa: E501
    )
    two, one = node_json(MODULE, "curveLayout", expression)
    # the axis runs from 19 to 61 examples (half a step of room each side): the points sit inside the plot
    assert two["points"][0]["px"] == 52 and two["points"][1]["px"] == 532
    assert two["points"][0]["py"] > two["points"][1]["py"]  # a higher macro-F1 is higher on screen
    assert two["series"][0]["segments"][0]["band"] != ""
    assert one["series"][0]["segments"][0]["band"] == ""  # a band needs two points
    assert one["points"][0]["px"] == 40 + (560 - 40 - 16) / 2


@needs_node
def test_the_curve_of_one_version_runs_from_zero_with_round_ticks():
    # one version at 120 examples per class had the ticks 119, 120 and 121
    box = "{width: 560, height: 220, left: 40, right: 16, top: 12, bottom: 30}"
    expression = (
        f"[curveLayout([{{number: 1, x: 120, value: 1, low: 0.92, high: 1}}], {box}),"
        " [0.3, 1, 1.83, 7, 20, 40, 41].map(roundStep)]"
    )
    layout, steps = node_json(MODULE, "curveLayout, roundStep", expression)
    assert [tick["value"] for tick in layout["xTicks"]] == [0, 50, 100, 150, 200]
    assert layout["points"][0]["px"] == 40 + (560 - 40 - 16) / 2  # 120 sits in the middle of 0 to 240
    assert steps == [1, 1, 2, 10, 20, 50, 50]


@needs_node
def test_the_curve_of_two_close_versions_has_whole_examples_and_points_inside_the_plot():
    points = (
        "[{number: 1, family: 'dino', familyName: 'DINOv2', x: 10.8, value: 0.7, low: 0.6, high: 0.8},"  # noqa: E501 (JavaScript)
        " {number: 2, family: 'ft', familyName: 'Fine-tune', x: 11.2, value: 0.75, low: 0.65, high: 0.85}]"  # noqa: E501 (JavaScript)
    )
    box = "{width: 560, height: 240, left: 40, right: 16, top: 16, bottom: 28}"
    layout = node_json(MODULE, "curveLayout", f"curveLayout({points}, {box})")
    assert [tick["value"] for tick in layout["xTicks"]] == [10, 11, 12]  # no 10.8 or 11.2 on the axis
    assert all(40 < point["px"] < 544 for point in layout["points"])  # neither point sits on the edge


@needs_node
def test_the_learning_curve_draws_one_line_per_family_with_points_of_the_same_examples_side_by_side():
    points = (
        "[{number: 1, family: 'ft', familyName: 'Fine-tuning', x: 10.7, value: 0.22, low: 0.1, high: 0.3},"  # noqa: E501 (JavaScript)
        " {number: 2, family: 'mem', familyName: 'Memory', x: 10.3, value: 0.55, low: 0.5, high: 0.6},"  # noqa: E501 (JavaScript)
        " {number: 3, family: 'mem', familyName: 'Memory', x: 20, value: 0.6, low: 0.5, high: 0.7},"  # noqa: E501 (JavaScript)
        " {number: 4, family: 'ft', familyName: 'Fine-tuning', x: 20, value: 0.7, low: 0.6, high: 0.8}]"  # noqa: E501 (JavaScript)
    )
    box = "{width: 1000, height: 240, left: 40, right: 16, top: 16, bottom: 28}"
    expression = (
        f"(() => {{ const layout = curveLayout({points}, {box}); return ["  # noqa: E501 (JavaScript)
        f"curveSeries({points}).map((item) => [item.family, item.name, item.tone, item.shape]), "
        "curveSeries(Array.from({length: 9}, (_, i) => ({number: i, family: `f${i}`, x: 1, value: 0.5}))).map((item) => `${item.tone} ${item.shape}`), "
        "layout.series.map((item) => [item.family, item.points.map((point) => point.number), item.segments[0].band !== '']), "  # noqa: E501 (JavaScript)
        "layout.points.map((point) => [point.number, Math.round(point.px * 10) / 10]), "
        "layout.xTicks.map((tick) => [tick.value, Math.round(tick.x * 10) / 10]) ]; })()"
    )
    families, nine, lines, placed, ticks = node_json(
        ("components", "learning-curve.js"), "curveLayout, curveSeries", expression
    )
    # one colour per family, in the order of the first version of each
    assert families == [["ft", "Fine-tuning", 0, "circle"], ["mem", "Memory", 1, "square"]]
    # eight colours in order; a ninth family takes the first colour again with another marker, so no two look alike
    assert [int(item.split()[0]) for item in nine] == [0, 1, 2, 3, 4, 5, 6, 7, 0] and len(set(nine)) == 9
    # each family joins its own versions only
    assert lines == [["ft", [1, 4], True], ["mem", [2, 3], True]]
    by_number = dict((number, px) for number, px in placed)
    # the same examples: fine-tuning on the left, memory on the right
    assert by_number[4] == 899.3 and by_number[3] == 911.3
    assert by_number[2] == 142.3 and by_number[1] == 173.7
    # whole numbers of examples on the axis (every 2), none past the right edge of the range
    assert ticks == [[10, 118.7], [12, 276], [14, 433.3], [16, 590.7], [18, 748], [20, 905.3]]


@needs_node
def test_a_line_joins_only_the_versions_measured_on_the_same_reference_images():
    points = (
        "[{number: 1, family: 'f', x: 5, value: 0.5, low: 0.4, high: 0.6, basis: '40:0'},"
        " {number: 2, family: 'f', x: 10, value: 0.6, low: 0.5, high: 0.7, basis: '40:0'},"
        " {number: 3, family: 'f', x: 15, value: 0.7, low: 0.6, high: 0.8, basis: '36:4'},"
        " {number: 4, family: 'f', x: 20, value: 0.8, low: 0.7, high: 0.9, basis: 'stale:4', stale: true},"
        " {number: 5, family: 'g', x: 20, value: 0.8, low: 0.7, high: 0.9, basis: '30:0'}]"
    )
    box = "{width: 560, height: 240, left: 40, right: 16, top: 16, bottom: 28}"
    expression = (
        f"[curveLayout({points}, {box}).series.map((item) => item.segments.map((part) => [part.numbers, part.band !== ''])),"  # noqa: E501 (JavaScript)
        f" unjoined({points})]"
    )
    segments, notes = node_json(MODULE, "curveLayout, unjoined", expression)
    assert segments == [[[[1, 2], True], [[3], False], [[4], False]], [[[5], False]]]
    # a family of one version is not "apart"; a stale version is named for its own reason
    assert notes == {"stale": [4], "apart": [3]}


@needs_node
def test_a_version_next_to_a_stale_one_only_is_not_called_measured_on_other_images():
    points = (
        "[{number: 1, family: 'f', x: 7, value: 0.5, low: 0.4, high: 0.6, basis: 'stale:1', stale: true},"
        " {number: 2, family: 'f', x: 8, value: 0.6, low: 0.5, high: 0.7, basis: '120:0'}]"
    )
    assert node_json(MODULE, "unjoined", f"unjoined({points})") == {"stale": [1], "apart": []}


@needs_node
def test_a_stale_version_of_a_type_that_measures_while_learning_is_asked_to_learn_again():
    shown = dom_run(
        MODULE,
        CURVE_POINTS
        + """
        const note = (texts) => mod.drawLearningCurve(points, texts).querySelector("[data-curve-note=stale]").textContent;
        return [note(), note(mod.ANOMALY_CURVE), note(mod.BOX_CURVE)];
        """,
    )
    # classification and anomaly have no Measure again: they measure only while learning
    assert shown == [
        "ui.evaluate.curve.stale_learn",
        "ui.evaluate.curve.stale_learn",
        "ui.evaluate.curve.stale",
    ]


@needs_node
def test_the_curve_names_the_versions_it_does_not_join_and_the_table_says_what_each_was_measured_on():
    shown = dom_run(
        MODULE,
        CURVE_POINTS
        + """
        const notes = [...drawn.querySelectorAll("[data-curve-note]")].map((note) => [note.dataset.curveNote, note.getAttribute("role")]);
        return { notes, heads: [...table.querySelectorAll("th")].map((th) => th.textContent) };
        """,
    )
    assert shown["notes"] == [["stale", "note"], ["apart", "note"]]
    assert "ui.evaluate.curve.measured_on" in shown["heads"]


def test_the_note_of_the_curve_says_lines_join_like_with_like():
    for lang in ("en", "pt"):
        texts = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{lang}.json").read_text(encoding="utf-8"))
        for key in ("stale", "stale_learn", "apart"):
            for form in ("one", "other"):
                assert "{versions}" in texts[f"ui.evaluate.curve.{key}.{form}"]
        assert "All versions are measured" not in texts["ui.evaluate.curve.note"]


@needs_node
def test_a_curve_of_shapes_follows_the_output_of_the_current_version():
    shown = dom_run(
        MODULE,
        """
        const card = (number, primary) => ({ number, measure: { status: "measured", primary, [primary]: { value: 0.5, low: 0.4, high: 0.6 }, n: { images: 36 } } });
        const cards = [card(1, "map50"), card(2, "miou"), card(3, "miou"), { number: 4, measure: { status: "not_enough_data", primary: "miou" } }];
        const pick = (current) => { const found = mod.shapeCurve(cards, current); return [found.cards.map((item) => item.number), found.texts.title]; };
        return [pick(null), pick(1), pick(2)];
        """,
    )
    assert shown[0] == [[2, 3], "ui.evaluate.curve.region_title"]  # the newest measured version is of regions
    assert shown[1] == [[1], "ui.evaluate.curve.mask_title"]
    assert shown[2] == [[2, 3], "ui.evaluate.curve.region_title"]


@needs_node
def test_versions_drawn_on_the_same_spot_are_named_once_and_the_table_keeps_every_name():
    shown = dom_run(
        MODULE,
        """
        const same = (number) => ({ number, family: "f", familyName: "F", x: 8, value: 1, low: 0.9, high: 1, basis: "36:0", n: 36 });
        const drawn = mod.drawLearningCurve([same(1), same(2), same(3), { ...same(4), x: 12, value: 0.5, low: 0.3, high: 0.7 }]);
        document.body.append(drawn);
        const names = [...drawn.querySelectorAll("svg text")].map((node) => node.textContent).filter((text) => /^m\\d$/.test(text));
        return [names, drawn.querySelectorAll("tbody tr").length];
        """,
    )
    assert shown == [["m1", "m4"], 4]


@needs_node
def test_the_anomaly_curve_counts_the_normal_images_learned_as_a_whole_number():
    shown = dom_run(
        MODULE,
        CURVE_POINTS
        + """
        const drawnAnomaly = mod.drawLearningCurve(points, mod.ANOMALY_CURVE);
        return [drawnAnomaly.querySelector(".chart-table td.num").textContent, table.querySelector("td.num").textContent,
                drawnAnomaly.querySelector("figcaption .muted").textContent];
        """,
    )
    assert shown == ["5", "5.0", "ui.evaluate.curve.anomaly_axis"]


@needs_node
def test_versions_that_all_learned_from_as_many_examples_are_ranked_and_each_one_named():
    shown = dom_run(
        MODULE,
        """
        const at = (number, family, value) => ({ number, family, familyName: family.toUpperCase(), x: 6, value, low: value - 0.1, high: value + 0.1, basis: "36:0", n: 36, current: number === 2 });
        const drawn = mod.drawLearningCurve([at(1, "a", 0.5), at(2, "b", 0.7), at(3, "a", 0.6), { ...at(4, "c", 0.6), x: 6.2 }]);
        const rows = [...drawn.querySelectorAll(".curve-rank li")];
        return {
          names: rows.map((row) => row.querySelector(".curve-rank-name").textContent),
          families: rows.map((row) => row.querySelector(".curve-rank-family").textContent),
          svg: drawn.querySelectorAll("svg.curve-svg").length,
          caption: drawn.querySelector("figcaption").textContent,
          table: drawn.querySelectorAll("tbody tr").length,
          same: [mod.sameExamples([at(1, "a", 0.5)]), mod.sameExamples([at(1, "a", 0.5), { ...at(2, "a", 0.5), x: 9 }])],
        };
        """,
    )
    # best first, a tie by the older version; every version named, no chart that spreads them off their x
    assert shown["names"] == ["m2", "m3", "m4", "m1"] and shown["families"] == ["B", "A", "C", "A"]
    assert shown["svg"] == 0 and "ui.evaluate.curve.same_x" in shown["caption"] and shown["table"] == 4
    assert shown["same"] == [False, False]
