# ruff: noqa: E501 (lines of JavaScript)
import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import STATIC_DIR, needs_node, read_label_css

ICONS_URL = json.dumps(STATIC_DIR.joinpath("js", "shell", "icons.js").as_uri())


@needs_node
def test_the_legend_draws_the_suggestion_as_a_neutral_chip_and_the_data_button_is_a_help_control():
    shown = dom_run(
        ("components", "provenance-legend.js"),
        "const icons = await import("
        + ICONS_URL
        + """);
        window.addEventListener = () => {};
        window.removeEventListener = () => {};
        const drawn = (name) => icons.icon(name).querySelector("path").getAttribute("d");
        const legend = mod.createProvenanceLegend().element;
        const folded = mod.createProvenanceLegend({ folded: true }).element;
        const button = folded.querySelector(".legend-toggle");
        const sample = legend.querySelector(".suggest-chip");
        return { parts: [sample.querySelector(".legend-swatch") !== null, sample.querySelector(".legend-bar") !== null],
          // no level icon: a lone check reads as accepted
          plain: [legend.querySelector(".is-likely"), sample.querySelector("svg")],
          // the diamond is the level Don't know: the button is the help icon
          help: [button.querySelector("path").getAttribute("d") === drawn("help"), drawn("help") !== drawn("question"), drawn("help") !== drawn("folder")],
          hidden: folded.querySelector(".provenance-legend").hidden };
        """,
    )
    assert shown["parts"] == [True, True]
    assert shown["plain"] == [None, None]
    assert shown["help"] == [True, True, True]
    assert shown["hidden"] is True
    assert "@media (min-width: 768px)" in read_label_css()
