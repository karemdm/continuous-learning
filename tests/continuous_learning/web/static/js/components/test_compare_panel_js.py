from tests.continuous_learning.web.page_helpers import read_static


def test_compare_does_not_send_the_same_pair_twice_in_a_row():
    panel = read_static("js", "components", "compare-panel.js")
    assert "if (key === s.asked)" in panel
    assert panel.index("s.asked = key;") < panel.index("/models/compare?a=")


def test_a_comparison_with_no_verdict_shows_one_empty_state_as_wide_as_the_row():
    panel = read_static("js", "components", "compare-panel.js")
    assert 'if (answer.verdict !== "not_enough_data") {' in panel
    assert ".compare-result { inline-size: 100%; }" in read_static("css", "models.css")
