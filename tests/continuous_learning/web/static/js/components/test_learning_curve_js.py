import json

from tests.continuous_learning.web.page_helpers import needs_node, node_json

from continuous_learning.web.pages import STATIC_DIR


def test_the_charts_and_the_matrix_have_a_table_for_the_same_numbers():
    js = STATIC_DIR / "js" / "components"
    assert "ui.models.chart.table" in (js / "learning-curve.js").read_text(encoding="utf-8")
    matrix = (js / "evaluate-measure.js").read_text(encoding="utf-8")
    assert 'el("table", { class: "table matrix" }' in matrix and 'scope: "row"' in matrix
    assert "ui.evaluate.matrix.missing" in matrix  # an old version that kept no matrix says so


@needs_node
def test_the_curve_layout_puts_more_examples_to_the_right_and_a_single_point_in_the_middle():
    points = "[{x: 20, value: 0.4, low: 0.3, high: 0.5}, {x: 60, value: 0.6, low: 0.5, high: 0.7}]"
    box = "{width: 560, height: 220, left: 40, right: 16, top: 12, bottom: 30}"
    expression = (
        f"[curveLayout({points}, {box}), curveLayout([{{x: 5, value: 0.5, low: 0.4, high: 0.6}}], {box})]"  # noqa: E501
    )
    two, one = node_json(("components", "learning-curve.js"), "curveLayout", expression)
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
    layout, steps = node_json(("components", "learning-curve.js"), "curveLayout, roundStep", expression)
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
    layout = node_json(("components", "learning-curve.js"), "curveLayout", f"curveLayout({points}, {box})")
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
        "layout.series.map((item) => [item.family, item.points.map((point) => point.number), item.segments[0].band !== '']), "  # noqa: E501 (JavaScript)
        "layout.points.map((point) => [point.number, Math.round(point.px * 10) / 10]), "
        "layout.xTicks.map((tick) => [tick.value, Math.round(tick.x * 10) / 10]) ]; })()"
    )
    families, lines, placed, ticks = node_json(
        ("components", "learning-curve.js"), "curveLayout, curveSeries", expression
    )
    # one colour per family, in the order of the first version of each
    assert families == [["ft", "Fine-tuning", 0, "circle"], ["mem", "Memory", 1, "circle"]]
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
    segments, notes = node_json(("components", "learning-curve.js"), "curveLayout, unjoined", expression)
    assert segments == [[[[1, 2], True], [[3], False], [[4], False]], [[[5], False]]]
    # a family of one version is not "apart"; a stale version is named for its own reason
    assert notes == {"stale": [4], "apart": [3]}


def test_the_curve_names_the_versions_it_does_not_join_and_the_note_says_lines_join_like_with_like():
    code = (STATIC_DIR / "js" / "components" / "learning-curve.js").read_text(encoding="utf-8")
    assert "ui.evaluate.curve.stale" in code and "ui.evaluate.curve.apart" in code
    assert "ui.evaluate.curve.measured_on" in code
    for lang in ("en", "pt"):
        texts = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{lang}.json").read_text(encoding="utf-8"))
        for key in ("stale", "apart"):
            for form in ("one", "other"):
                assert "{versions}" in texts[f"ui.evaluate.curve.{key}.{form}"]
        assert "All versions are measured" not in texts["ui.evaluate.curve.note"]
