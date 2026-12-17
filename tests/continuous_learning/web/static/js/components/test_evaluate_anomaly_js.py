# ruff: noqa: E501 (lines of JavaScript)
"""The anomaly measure of Evaluate: what the threshold catches first, the image AUROC in the details."""

import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import STATIC_DIR, needs_node, node_json

MODULE = ("components", "evaluate-anomaly.js")
CARD_URL = json.dumps(STATIC_DIR.joinpath("js", "components", "version-card.js").as_uri())

MEASURE = """
const share = (hits, n) => ({ hits, n, value: hits / n, low: 0, high: 1 });
const measure = (counted) => ({
  status: "measured", n: 30, auroc: { value: 0.9, low: 0.8, high: 0.95 },
  at_threshold: { defects_found: share(1, 12), normal_flagged: share(2, 18), ...(counted ? { counted } : {}) },
});
"""


@needs_node
def test_a_version_that_finds_fewer_than_half_the_defects_misses_most_of_them():
    found = node_json(
        MODULE,
        "missesMost, foundOf, shareRange",
        "[missesMost({at_threshold: {defects_found: {value: 1 / 12}}}),"
        " missesMost({at_threshold: {defects_found: {value: 0.5}}}), missesMost({}),"
        " foundOf({measure: {at_threshold: {defects_found: {hits: 1, n: 12}}}}), foundOf({}),"
        " shareRange({hits: 0, n: 0, value: null})]",
    )
    assert found == [True, False, False, {"found": "1", "defects": "12"}, {}, "–"]


@needs_node
def test_the_shares_at_the_threshold_lead_and_the_auroc_is_a_closed_detail():
    shown = dom_run(
        MODULE,
        MEASURE
        + """
        const note = document.createElement("p");
        note.className = "note";
        const drawn = mod.drawAnomalyMeasure({ measure: measure(null) }, [note, null]);
        const details = drawn.querySelector("details");
        return {
          order: drawn.children.map((child) => child.className || child.localName),
          values: drawn.querySelectorAll(".metrics")[0].querySelectorAll(".metric-value").map((value) => value.textContent),
          details: [details.className, details.hasAttribute("open"), details.querySelector(".note") !== null],
          missed: drawn.querySelector("[role=status]").textContent,
        };
        """,
    )
    assert shown["order"] == ["muted", "metrics", "notice-inline", "anomaly-rank"]
    assert shown["values"] == ["1", "2"]
    assert shown["details"] == ["anomaly-rank", False, True]
    assert shown["missed"] == "ui.evaluate.anomaly.misses"


@needs_node
def test_cross_fitted_shares_say_how_they_were_counted():
    shown = dom_run(
        MODULE,
        MEASURE
        + """
        const cards = await import("""
        + CARD_URL
        + """);
        const counted = (drawn) => drawn.querySelector("[data-anomaly-counted]")?.textContent ?? null;
        const line = (counted) => cards.measureTiles({ measure: measure(counted) }).querySelector(".anomaly-shares").textContent;
        return [
          counted(mod.drawAnomalyMeasure({ measure: measure("cross_fitted") }, [])),
          counted(mod.drawAnomalyMeasure({ measure: measure(null) }, [])),
          line("cross_fitted"), line(null),
        ];
        """,
    )
    assert shown == [
        "ui.evaluate.anomaly.cross_fitted",
        None,
        "ui.models.card.anomaly_at_threshold_cross_fitted",
        "ui.models.card.anomaly_at_threshold",
    ]
