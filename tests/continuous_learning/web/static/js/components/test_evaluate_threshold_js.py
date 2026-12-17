"""The Threshold card of Evaluate: a goal, its preview on the images kept to measure, and the goal kept."""

# ruff: noqa: E501 (lines of JavaScript)
import json

from tests.continuous_learning.web.dom_stub import dom_run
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


@needs_node
def test_using_a_threshold_keeps_the_goal_and_never_makes_a_version_current():
    shown = dom_run(
        ("components", "evaluate-threshold.js"),
        """
        const region = document.createElement("div");
        region.setAttribute("id", "toasts");
        document.body.append(region);
        globalThis.MutationObserver = class { observe() {} disconnect() {} };
        const asked = [];
        const share = { hits: 9, n: 10, value: 0.9, low: 0.6, high: 1 };
        globalThis.fetch = async (url, init) => {
          asked.push([init?.method ?? "GET", String(url), init?.body ? JSON.parse(init.body) : null]);
          const answer = init?.method === "PUT" ? { threshold_choice: { goal: "defects", target: 0.9 } } : { status: "measured", n: 20, floor: 5, preview: { defects_found: share, normal_flagged: share } };
          return { ok: true, status: 200, headers: new Headers(), json: async () => answer };
        };
        const card = mod.createThreshold("/api/p/anomaly");
        mod.showThreshold(card, { number: 3, measure: { status: "measured" } });
        await tick();
        card.element.querySelector(".likely-actions .btn-primary").click();
        await tick();
        await tick();
        return asked;
        """,
    )
    get = ["GET", "/api/p/anomaly/models/3/threshold?goal=defects&target=0.9", None]
    put = ["PUT", "/api/p/anomaly/models/3/threshold", {"goal": "defects", "target": 0.9}]
    assert shown[:2] == [get, put]
    assert all("models/current" not in url for _, url, _ in shown)


def test_evaluate_shows_the_threshold_card_only_for_the_anomaly_type():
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
