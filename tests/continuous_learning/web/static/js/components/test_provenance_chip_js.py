from tests.continuous_learning.web.page_helpers import read_label_screen, read_static


def test_the_anomaly_suggestion_chip_says_the_side_first():
    chip = read_static("js", "components", "provenance-chip.js")
    assert 'anomaly && !item.reserved ? t("ui.learn.suggestion.abnormal"' in chip
    assert "suggestedName(named, anomaly)" in chip
    screen = read_label_screen()
    assert "rejectedItems(s, guess), s.project.type === ANOMALY)" in screen
    assert "anomaly: s.project.type === ANOMALY" in screen
    info = read_static("js", "components", "label-info.js")
    assert "suggestion.anomaly === true" in info
