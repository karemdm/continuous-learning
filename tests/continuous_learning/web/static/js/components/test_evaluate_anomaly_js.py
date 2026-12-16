"""The anomaly measure of Evaluate: what the threshold catches first, the image AUROC in the details."""

from tests.continuous_learning.web.page_helpers import needs_node, node_json, read_static


@needs_node
def test_a_version_that_finds_fewer_than_half_the_defects_misses_most_of_them():
    found = node_json(
        ("components", "evaluate-anomaly.js"),
        "missesMost, foundOf, shareRange",
        "[missesMost({at_threshold: {defects_found: {value: 1 / 12}}}),"
        " missesMost({at_threshold: {defects_found: {value: 0.5}}}), missesMost({}),"
        " foundOf({measure: {at_threshold: {defects_found: {hits: 1, n: 12}}}}), foundOf({}),"
        " shareRange({hits: 0, n: 0, value: null})]",
    )
    assert found == [True, False, False, {"found": "1", "defects": "12"}, {}, "–"]


def test_the_shares_at_the_threshold_lead_and_the_auroc_is_a_closed_detail():
    script = read_static("js", "components", "evaluate-anomaly.js")
    draw = script[script.index("export function drawAnomalyMeasure") :]
    assert draw.index("tiles, apart, missed, rankDetails(measure, notes)") > 0
    assert (
        'el("details", { class: "anomaly-rank" }' in script
        and "open" not in script.split("anomaly-rank")[1][:40]
    )


def test_cross_fitted_shares_say_how_they_were_counted():
    script = read_static("js", "components", "evaluate-anomaly.js")
    assert 'counted === "cross_fitted"' in script and "ui.evaluate.anomaly.cross_fitted" in script
    card = read_static("js", "components", "version-card.js")
    assert "ui.models.card.anomaly_at_threshold_cross_fitted" in card
