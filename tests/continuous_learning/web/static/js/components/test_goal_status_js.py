import json

from tests.continuous_learning.web.page_helpers import needs_node, node_json, read_static

from continuous_learning.web.pages import STATIC_DIR


@needs_node
def test_the_anomaly_line_counts_normal_images_against_what_the_suggestions_need():
    short, enough = node_json(
        ("components", "goal-status.js"), "normalText", "[normalText(2), normalText(7)]"
    )
    assert short == "ui.goal.anomaly.short" and enough == "ui.goal.anomaly.enough"


def test_the_anomaly_type_never_says_that_classes_are_under_the_goal():
    code = read_static("js", "components", "goal-status.js")
    assert "project.type === ANOMALY ? project.classes?.find((item) => item.reserved)?.id" in code
    assert "status.normal === null ? underText(status.under, status.goal) : normalText(status.normal)" in code
    for language in ("en", "pt"):
        texts = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8"))
        for key in ("ui.goal.anomaly.short", "ui.goal.anomaly.enough"):
            assert "{minimum}" in texts[f"{key}.other"] or key.endswith("enough")
            assert "Normal" in texts[f"{key}.one"] and "{shown}" in texts[f"{key}.other"]
