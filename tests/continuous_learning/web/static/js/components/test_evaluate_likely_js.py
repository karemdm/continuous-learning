# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node, node_json


@needs_node
def test_the_likely_card_reads_the_target_draws_the_curve_inside_its_box_and_lists_the_level_now():
    found = node_json(
        ("components", "evaluate-likely.js"),
        "readTarget, likelyErrorText, nowText, targetText, TARGET_DEFAULT",
        "[readTarget('95'), readTarget('99,5'), readTarget('40'), readTarget(''), readTarget('abc'),"
        " TARGET_DEFAULT,"
        " likelyErrorText({code: 'coverage_not_available', params: {reason: 'answers_not_kept'}}),"
        " likelyErrorText({code: 'likely_level_not_on_curve', params: {model: 2, low: 0.1, high: 0.9}}),"
        " nowText({n: 100, current: {n: 0}}, 'classification'),"
        " nowText({n: 100, current: {n: 4, coverage: 0.04, enough: false}}, 'classification'),"
        " nowText({n: 100, current: {n: 60, coverage: 0.6, enough: true,"
        " accuracy: {value: 0.9, low: 0.8, high: 0.95}}}, 'anomaly'),"
        " targetText({n: 100, target: {target: 0.995, reachable: false, level: null}}),"
        " targetText({n: 100, target: {target: 0.9, reachable: true,"
        " level: {n: 50, coverage: 0.5, accuracy: {value: 0.96, low: 0.91, high: 0.99}}}}),"
        " targetText({n: 36, target: {target: 0.9, reachable: true, level: {n: 36, coverage: 1, accuracy: {value: 1, low: 0.9, high: 1}},"
        " apart: {n: 20, coverage: 0.55, accuracy: {value: 0.95, low: 0.8, high: 0.99}}}}),"
        " targetText({n: 36, target: {target: 0.9, reachable: false, reason: 'unreachable_apart', level: {n: 36, coverage: 1},"
        " apart: {n: 4, coverage: 0.11, accuracy: null}}})]",
    )
    assert found[13:] == ["ui.likely.reached_apart", "ui.likely.unreachable_apart"]
    assert found[:6] == [0.95, 0.995, None, None, None, 90]
    assert found[6:8] == ["ui.likely.unavailable.answers", "ui.likely.unavailable.level"]
    assert found[8] == "ui.likely.now_none" and found[9] == "ui.likely.now_short"
    assert found[10] == "ui.likely.now_anomaly" and found[11] == "ui.likely.unreachable"
    assert found[12] == "ui.likely.reached"
    rows = (
        "[{level: 0.9, n: 10, coverage: 0.1, enough: true, accuracy: {value: 1, low: 0.72, high: 1}},"
        " {level: 0.5, n: 50, coverage: 0.5, enough: true, accuracy: {value: 0.9, low: 0.62, high: 0.97}},"
        " {level: 0.1, n: 90, coverage: 0.9, enough: true, accuracy: {value: 0.8, low: 0.7, high: 0.88}}]"
    )
    box = "{width: 560, height: 240, left: 44, right: 16, top: 18, bottom: 30}"
    found = node_json(
        ("components", "likely-chart.js"),
        "likelyLayout, axisFloor, tableRows, edgeAnchor",
        f"(() => {{ const rows = {rows}; const box = {box}; const layout = likelyLayout(rows, box, 0.95);"
        " return [layout.floor, layout.points.map((p) => [Math.round(p.px), Math.round(p.py)]),"
        " layout.band.split(' ').length, layout.yTicks.map((tick) => tick.value),"
        " axisFloor(rows, 0.5), tableRows(rows, {level: 0.3, n: 70, coverage: 0.7}).map((row) => row.level),"
        " tableRows(rows, rows[1]).length, edgeAnchor(540, box), edgeAnchor(50, box),"
        " edgeAnchor(300, box)]; })()",
    )
    floor, points, band, ticks, half, ordered, same, right, left, middle = found
    assert floor == 0.6 and ticks == [0.6, 0.8, 1]  # a tenth under the lowest interval, never cut
    assert points[0] == [94, 18] and points[-1][0] == 494 and all(18 <= y <= 210 for _, y in points)
    assert band == 6 and half == 0.4
    assert ordered == [0.9, 0.5, 0.3, 0.1] and same == 3
    assert (right, left, middle) == ("end", "start", "middle")


@needs_node
def test_an_unreachable_target_says_why_next_to_the_message():
    # a perfect 20/20 said only "95% right is not reachable"; the interval was in a footnote
    curve = (
        "[{n: 20, right: 20, accuracy: {value: 1, low: 0.839, high: 1}},"
        " {n: 25, right: 24, accuracy: {value: 0.96, low: 0.8, high: 0.99}}, {n: 4, right: 4}]"
    )
    found = node_json(
        ("components", "evaluate-likely.js"),
        "surestRow, targetText",
        f"[surestRow({curve}).n, surestRow([{{n: 3}}]),"
        f" targetText({{n: 20, curve: {curve}, target: {{target: 0.95, reachable: false, level: null}}}})]",
    )
    assert found == [20, None, "ui.likely.unreachable_why"]


@needs_node
def test_the_level_already_kept_for_the_target_is_not_offered_again():
    reached = "{target: {target: 0.9, reachable: true, level: {level: 0.9033}}}"
    found = node_json(
        ("components", "evaluate-likely.js"),
        "isKept",
        f"[isKept({{target: 0.9, level: 0.9033}}, {reached}),"
        f" isKept({{target: 0.95, level: 0.9033}}, {reached}),"
        f" isKept({{target: 0.9, level: 0.8}}, {reached}), isKept(undefined, {reached}),"
        " isKept({target: 0.9, level: 0.9033}, {target: {target: 0.9, reachable: false, level: null}})]",
    )
    assert found == [True, False, False, False, False]


@needs_node
def test_the_level_now_is_written_once_when_the_measure_of_the_version_gives_it():
    shown = dom_run(
        ("components", "evaluate-likely.js"),
        """
        const found = { status: "measured", n: 40, current: { n: 30, coverage: 0.75, enough: true, accuracy: { value: 0.9, low: 0.8, high: 0.95 } },
          target: { target: 0.9, reachable: false, level: null }, curve: [] };
        const lines = (card, type) => mod.drawLikely({ type, card, target: 90 }, found).filter((node) => node.className === "likely-now-line").length;
        return [lines({ number: 1, measure: { status: "measured", likely: { n: 30 } } }, "classification"),
          lines({ number: 1, measure: { status: "measured", auroc: {} } }, "anomaly")];
        """,
    )
    assert shown == [0, 1]


@needs_node
def test_the_button_that_keeps_the_level_shows_only_when_there_is_a_level_to_keep():
    shown = dom_run(
        ("components", "evaluate-likely.js"),
        """
        const target = (reachable) => ({ target: 0.9, reachable, level: reachable ? { level: 0.9, coverage: 0.5, n: 20, accuracy: { value: 0.95, low: 0.9, high: 1 } } : null });
        const found = (reachable) => ({ status: "measured", n: 40, current: null, target: target(reachable), curve: [] });
        const card = (choice) => ({ number: 2, measure: { status: "measured" }, likely_choice: choice });
        const buttons = (reachable, choice = null) => mod.drawLikely({ type: "classification", card: card(choice), target: 90 }, found(reachable))
          .filter((node) => node.className === "likely-target").map((node) => node.querySelectorAll(".likely-use").length)[0];
        return [buttons(true), buttons(false), buttons(true, { target: 0.9, level: 0.9, n: 20, coverage: 0.5, measured: 40, accuracy: { value: 0.95, low: 0.9, high: 1 } })];
        """,
    )
    assert shown == [1, 0, 0]


@needs_node
def test_no_chart_when_no_level_answers_enough_images_likely():
    shown = dom_run(
        ("components", "evaluate-likely.js"),
        """
        const row = { level: 0.9, n: 12, coverage: 0.4, right: 11, enough: true, accuracy: { value: 0.9, low: 0.6, high: 1 } };
        const found = (curve) => ({ status: "measured", n: 30, current: null, target: { target: 0.9, reachable: false, level: null }, curve });
        const drawn = (curve) => mod.drawLikely({ type: "anomaly", card: { number: 1, measure: { status: "measured" } }, target: 90 }, found(curve))
          .map((node) => node.querySelectorAll(".curve-chart").length + (node.className === "curves" ? 1 : 0)).reduce((a, b) => a + b, 0);
        return [drawn([]), drawn([{ ...row, enough: false, accuracy: undefined }]), drawn([row]) > 0];
        """,
    )
    assert shown == [0, 0, True]


@needs_node
def test_the_target_field_starts_from_the_target_in_force():
    chosen = (
        "[{number: 3, likely_choice: {target: 0.995, chosen_at: '2026-12-02'}},"
        " {number: 1, likely_choice: {target: 0.8, chosen_at: '2026-12-01'}}]"
    )
    found = node_json(
        ("components", "evaluate-likely.js"),
        "startTarget",
        f"[startTarget({{likely_level: {{target: 0.96}}}}), startTarget({{likely_level: {{target: 0.9}}}}, {chosen}),"
        " startTarget({likely_level: {target: null}}), startTarget(null)]",
    )
    # the target chosen last (on any version) first, then the one the version used, then 90%
    assert found == [96, 99.5, 90, 90]
