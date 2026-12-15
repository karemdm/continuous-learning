from tests.continuous_learning.web.page_helpers import read_static


def test_the_table_toggles_of_the_likely_card_and_the_learning_curve_are_44_px_on_a_phone():
    for name in ("likely-chart.js", "learning-curve.js"):
        assert "btn btn-secondary btn-sm chart-table-toggle" in read_static("js", "components", name)
    css = read_static("css", "models.css")
    assert ".chart-table-toggle { min-block-size: 44px; }" in css
