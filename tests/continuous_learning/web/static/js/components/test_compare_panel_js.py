from tests.continuous_learning.web.page_helpers import read_static


def test_compare_does_not_send_the_same_pair_twice_in_a_row():
    panel = read_static("js", "components", "compare-panel.js")
    assert "if (key === s.asked)" in panel
    assert panel.index("s.asked = key;") < panel.index("/models/compare?a=")


def test_compare_of_the_anomaly_type_draws_the_image_auroc_and_the_two_sides():
    panel = read_static("js", "components", "compare-panel.js")
    assert 'result.primary === "auroc"' in panel and "drawAnomalyVerdict(result, families, cards)" in panel
    assert "ui.models.compare.difference_auroc" in panel and "result.sides.map" in panel
    assert "ui.models.compare.help.not_enough_sides" in panel


def test_a_comparison_with_no_verdict_shows_one_empty_state_as_wide_as_the_row():
    panel = read_static("js", "components", "compare-panel.js")
    assert "function drawNoVerdict(result, help, table) {" in panel and "reserveLink()), table);" in panel
    assert panel.count('if (result.verdict === "not_enough_data") {') == 2
    assert 'if (answer.verdict !== "not_enough_data") {' in panel
    assert ".compare-result { inline-size: 100%; }" in read_static("css", "models.css")
