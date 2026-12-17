# ruff: noqa: E501 (lines of JavaScript)
import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import STATIC_DIR, needs_node, read_static

CURVE_URL = json.dumps(STATIC_DIR.joinpath("js", "components", "learning-curve.js").as_uri())


@needs_node
def test_the_table_toggles_of_the_likely_card_and_the_learning_curve_are_44_px_on_a_phone():
    shown = dom_run(
        ("components", "likely-chart.js"),
        "const curves = await import("
        + CURVE_URL
        + """);
        const row = (level, coverage, value) => ({ level, coverage, enough: true, n: 40, right: 36, accuracy: { value, low: value - 0.1, high: value }});
        const likely = mod.drawLikelyChart({ n: 100, curve: [row(0.5, 0.4, 0.95), row(0.3, 0.8, 0.85)], current: null, target: null });
        const curve = curves.drawLearningCurve([{ number: 1, family: "f", x: 5, value: 0.5, low: 0.4, high: 0.6 }]);
        const toggled = likely.querySelector(".chart-table-toggle");
        toggled.click();
        return { classes: [likely, curve].map((drawn) => drawn.querySelector(".chart-table-toggle").className),
          opened: [toggled.getAttribute("aria-expanded"), toggled.textContent] };
        """,
    )
    assert shown["classes"] == ["btn btn-secondary btn-sm chart-table-toggle"] * 2
    assert shown["opened"] == ["true", "ui.models.chart.hide_table"]
    assert ".chart-table-toggle { min-block-size: 44px; }" in read_static("css", "models.css")
