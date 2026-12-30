# ruff: noqa: E501 (lines of JavaScript)
import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import STATIC_DIR, needs_node, node_json, read_static

CURVE_URL = json.dumps(STATIC_DIR.joinpath("js", "components", "learning-curve.js").as_uri())
RUN_URL = json.dumps(STATIC_DIR.joinpath("js", "components", "run-chart.js").as_uri())


@needs_node
def test_the_table_toggles_of_every_chart_are_44_px_on_a_phone_and_a_training_redraw_keeps_its_table_open():
    shown = dom_run(
        ("components", "likely-chart.js"),
        "const curves = await import("
        + CURVE_URL
        + """);
        const runs = await import("""
        + RUN_URL
        + """);
        const row = (level, coverage, value) => ({ level, coverage, enough: true, n: 40, right: 36, accuracy: { value, low: value - 0.1, high: value }});
        const likely = mod.drawLikelyChart({ n: 100, curve: [row(0.5, 0.4, 0.95), row(0.3, 0.8, 0.85)], current: null, target: null });
        const curve = curves.drawLearningCurve([{ number: 1, family: "f", x: 5, value: 0.5, low: 0.4, high: 0.6 }]);
        const toggled = likely.querySelector(".chart-table-toggle");
        toggled.click();
        const training = runs.drawCurves({ history: [{ epoch: 1, loss: 0.5, val_macro_f1: 0.4 }], epochs: 2 }, 1, { open: true });
        return { classes: [likely, curve, training].map((drawn) => drawn.querySelector(".chart-table-toggle").className),
          training: [training.querySelector(".chart-table").hidden, training.querySelector(".chart-table-toggle").getAttribute("aria-expanded")],
          opened: [toggled.getAttribute("aria-expanded"), toggled.textContent] };
        """,
    )
    assert shown["classes"] == ["btn btn-secondary btn-sm chart-table-toggle"] * 3
    assert shown["training"] == [False, "true"]
    assert shown["opened"] == ["true", "ui.models.chart.hide_table"]
    assert ".chart-table-toggle { min-block-size: 44px; }" in read_static("css", "models.css")


@needs_node
def test_now_on_the_target_level_gets_one_name_and_a_name_on_the_top_line_goes_under_its_mark():
    shown = dom_run(
        ("components", "likely-chart.js"),
        """
        const row = (level, coverage, value) => ({ level, coverage, enough: true, n: 40, right: 40, accuracy: { value, low: value - 0.2, high: value }});
        const curve = [row(0.9, 0.4, 1), row(0.5, 1, 1)];
        const names = (current, level) => [...mod.drawLikelyChart({ n: 40, curve, current, target: { target: 0.9, reachable: true, level } }).querySelectorAll("text")].map((node) => [node.textContent, Number(node.getAttribute("y"))]).filter(([text]) => text.startsWith("ui.likely.chart.now") || text === "ui.likely.chart.level");
        return [names(curve[1], curve[1]), names(curve[1], curve[0])];
        """,
    )
    same, apart = shown
    assert [name for name, _ in same] == ["ui.likely.chart.now_level"]  # one mark, one name
    assert sorted(name for name, _ in apart) == ["ui.likely.chart.level", "ui.likely.chart.now"]
    assert all(y > 18 for _, y in apart)  # under the 100% line (y 18), never across it


@needs_node
def test_the_name_of_the_target_level_moves_a_line_away_from_now_when_both_would_overlap():
    box = "{top: 16, height: 240, bottom: 28}"
    found = node_json(
        ("components", "likely-chart.js"),
        "levelNameY",
        f"[levelNameY({{x: 500, y: 60}}, {{x: 505, y: 50}}, {box}), levelNameY({{x: 500, y: 60}}, {{x: 300, y: 50}}, {box}),"
        f" levelNameY({{x: 500, y: 60}}, null, {box}), levelNameY({{x: 500, y: 20}}, {{x: 505, y: 40}}, {box})]",
    )
    # stacked over "Now"; left alone when far apart or with no "Now"; under "Now" when there is no room above
    assert found == [36, 48, 48, 54]
