# ruff: noqa: E501 (lines of JavaScript)
import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node, node_json

from continuous_learning.web.pages import STATIC_DIR

MODULE = ("components", "goal-status.js")


@needs_node
def test_the_anomaly_line_counts_normal_images_against_what_the_suggestions_need():
    short, enough = node_json(MODULE, "normalText", "[normalText(2), normalText(7)]")
    assert short == "ui.goal.anomaly.short" and enough == "ui.goal.anomaly.enough"


@needs_node
def test_the_anomaly_type_never_says_that_classes_are_under_the_goal():
    shown = dom_run(
        MODULE,
        """
        globalThis.fetch = async (url) => ({ ok: true, status: 200, headers: new Headers(),
          json: async () => (String(url).endsWith("/goal") ? { per_class: 5 } : { per_class: { n: 7, d1: 1, d2: 0 } }) });
        const line = async (type) => {
          const made = mod.createGoalLine({ id: "p1", type, classes: [{ id: "n", reserved: true }, { id: "d1" }, { id: "d2" }] });
          await made.refresh();
          return [made.element.hidden, made.element.textContent];
        };
        return [await line("anomaly"), await line("classification")];
        """,
    )
    # seven Normal images reach the goal; the two defect classes under it are not counted
    assert shown == [[False, "ui.goal.anomaly.enough"], [False, "ui.goal.under"]]
    for language in ("en", "pt"):
        texts = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8"))
        for key in ("ui.goal.anomaly.short", "ui.goal.anomaly.enough"):
            assert "{minimum}" in texts[f"{key}.other"] or key.endswith("enough")
            assert "Normal" in texts[f"{key}.one"] and "{shown}" in texts[f"{key}.other"]


@needs_node
def test_the_goal_sentences_name_the_unit_of_the_goal_in_both_languages():
    for language in ("en", "pt"):
        texts = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8"))
        for key in ("ui.goal.under.one", "ui.goal.under.other", "ui.goal.met"):
            assert "{shown}" in texts[key] and "{goal:" in texts[key]
