"""The Threshold card of Evaluate: a goal, its preview on the images kept to measure, and the goal kept."""

import json

from tests.continuous_learning.web.page_helpers import needs_node, node_json, read_static

from continuous_learning.web.pages import STATIC_DIR


@needs_node
def test_the_card_reads_the_percent_of_each_goal_and_says_which_threshold_a_version_used():
    found = node_json(
        ("components", "evaluate-threshold.js"),
        "readPercent, usedText, GOALS",
        "[readPercent('90', 'defects'), readPercent('0', 'defects'), readPercent('0', 'false_alarms'),"
        " readPercent('99,5', 'false_alarms'), readPercent('', 'defects'), GOALS.defects.start,"
        " usedText(3, {source: 'target', goal: 'defects', target: 0.9, model: 2}, 10),"
        " usedText(3, {source: 'own', goal: 'defects', target: 0.9, model: 2}, 10)]",
    )
    assert found[:6] == [90, None, 0, None, None, 90]
    assert found[6:] == ["ui.threshold.used_target", "ui.threshold.used_own"]


def test_using_a_threshold_keeps_the_goal_and_never_makes_a_version_current():
    script = read_static("js", "components", "evaluate-threshold.js")
    assert 'method: "PUT", quiet: true, body: { goal: s.goal, target: s.percent / 100 }' in script
    assert "models/current" not in script
    page = read_static("js", "pages", "evaluate.js")
    assert "project.type === ANOMALY ? createThreshold(data.base) : null" in page


def test_the_words_of_the_card_exist_in_both_languages():
    en, pt = (
        json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8"))
        for language in ("en", "pt")
    )
    keys = [key for key in en if key.startswith(("ui.threshold.", "ui.evaluate.anomaly."))]
    assert len(keys) > 30 and all(pt.get(key) for key in keys)
    assert en["ui.evaluate.next.missed"] and pt["ui.evaluate.next.missed"]
