# ruff: noqa: E501 (lines of JavaScript)
import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import STATIC_DIR, needs_node, node_json, read_static

from continuous_learning.core.errors import texts

MODULE = ("components", "likely-choice.js")
EVALUATE_URL = json.dumps(STATIC_DIR.joinpath("js", "components", "evaluate-likely.js").as_uri())
CARD_URL = json.dumps(STATIC_DIR.joinpath("js", "components", "version-card.js").as_uri())


@needs_node
def test_the_chosen_likely_level_is_the_last_one_written_with_its_shares_rounded_down():
    cards = (
        "[{number: 1, likely_choice: {chosen_at: '2026-12-01T10:00:00+00:00'}}, {number: 2},"
        " {number: 3, likely_choice: {chosen_at: '2026-12-02T10:00:00+00:00'}}]"
    )
    found = node_json(
        MODULE,
        "latestChoice, percentDown, targetPercent, choiceText",
        f"[latestChoice({cards}).model, latestChoice([{{number: 1}}]), latestChoice(undefined),"
        " percentDown(0.996),"
        " percentDown(0.5), targetPercent(0.995), targetPercent(0.95),"
        " choiceText(3, {accuracy: {value: 0.9, low: 0.8, high: 0.95}}, 'classification', true)]",
    )
    assert found[:3] == [3, None, None]
    assert found[3] == "99%" and found[4] == "50%"  # 99.6% right never reads as 100%
    assert found[5] == "99.5%" and found[6] == "95%" and found[7] == "ui.likely.chosen_short"


@needs_node
def test_likely_shares_use_one_rounding_rule_the_count_as_usual_the_interval_never_narrower():
    words = json.dumps(
        {"ui.likely.cover": "{shown}/{total} ({share})", "ui.likely.right": "{value} ({low}-{high})"}
    )
    i18n_url = json.dumps(STATIC_DIR.joinpath("js", "shell", "i18n.js").as_uri())
    measure_url = json.dumps(STATIC_DIR.joinpath("js", "components", "evaluate-measure.js").as_uri())
    found = dom_run(
        MODULE,
        f"""globalThis.fetch = async () => ({{ ok: true, status: 200, json: async () => ({words}) }});
        await (await import({i18n_url})).setLanguage("en", false);
        const {{ likelyText }} = await import({measure_url});
        const accuracy = {{ value: 0.6667, low: 0.4, high: 0.9093 }};
        const measured = likelyText({{ n: 123, share: 123 / 130, right: 8, accuracy }}, 0, 0.9).params;
        return [mod.percentUp(0.9093), mod.percentDown(0.9093), mod.coverText({{ n: 123, coverage: 123 / 130 }}, 130),
                mod.rightText(accuracy), measured.share, measured.low, measured.high];""",
    )
    # Measure and the curve write 123 of 130 (94.6%) and the high end 90.9% the same way
    assert found == ["91%", "90%", "123/130 (95%)", "66% (40%-91%)", "95%", "40%", "91%"]


@needs_node
def test_a_version_says_which_likely_level_it_used_and_why_it_kept_its_own():
    accuracy = "{value: 0.97, low: 0.92, high: 0.99}"
    used = (
        "{source: 'target', target: 0.95, from_model: 3, n: 40, coverage: 0.5, measured: 80,"
        f" accuracy: {accuracy}}}"
    )
    found = node_json(
        MODULE,
        "usedText",
        f"[usedText(4, {used}, 'classification'), usedText(4, {used}, 'anomaly'),"
        " usedText(4, {source: 'own', target: 0.95, from_model: 3, reason: 'unreachable'}, 'classification'),"
        " usedText(4, {source: 'own', target: 0.95, from_model: 3, reason: 'not_enough_data'}, 'anomaly'),"
        " usedText(4, {source: 'own', target: null}, 'classification'), usedText(4, undefined, 'anomaly'),"
        " usedText(4, {target: null, level: null}, 'classification', {status: 'too_few_examples', min_support: 30}),"
        " usedText(4, {target: null, level: null}, 'classification', {status: 'too_few_examples'}),"
        " usedText(4, {target: null, level: null}, 'classification', {status: 'unreachable'}),"
        " usedText(4, {target: null, level: 0.4}, 'classification', {status: 'calibrated'}),"
        " usedText(4, {source: 'own', target: null, level: null}, 'anomaly')]",
    )
    assert found == [
        "ui.likely.used_target",
        "ui.likely.used_target_anomaly",
        "ui.likely.used_unreachable",
        "ui.likely.used_short",
        "ui.likely.used_own",
        "",
        "ui.likely.none_few",  # a version with no level says why instead of "kept its own level"
        "ui.likely.none_few_plain",
        "ui.likely.none_unreachable",
        "ui.likely.used_own",
        "",  # no level and no reason here: the card already says there is no Likely
    ]
    for language in ("en", "pt"):
        words = texts(language)
        for key in ("used_target", "used_target_anomaly", "used_unreachable", "used_short"):
            assert "{target}" in words[f"ui.likely.{key}"] and "{from}" in words[f"ui.likely.{key}"]
        assert "{min}" in words["ui.likely.none_few"] and "{n}" in words["ui.likely.none_few_plain"]


@needs_node
def test_the_likely_card_and_the_version_card_show_the_level_the_version_used():
    shown = dom_run(
        MODULE,
        "const likely = await import("
        + EVALUATE_URL
        + ");\nconst versions = await import("
        + CARD_URL
        + """);
        const own = { source: "own", target: 0.95, from_model: 3, reason: "unreachable" };
        const drawn = likely.drawLikely({ card: { number: 4, likely_level: own }, type: "classification" }, { status: "none" });
        const plain = likely.drawLikely({ card: { number: 4 }, type: "classification" }, { status: "none" });
        const note = versions.likelyUsedNote({ number: 4, type: "classification", likely_level: own });
        return { drawn: drawn.map((node) => [node.className, node.textContent]), plain: plain.length,
          note: note.textContent, none: versions.likelyUsedNote({ number: 4, type: "classification" }) };
        """,
    )
    assert shown["drawn"] == [
        ["notice-inline likely-used", "ui.likely.used_unreachable"],
        ["muted", "ui.likely.none"],
    ]
    assert shown["plain"] == 1
    assert shown["note"] == "ui.likely.used_unreachable ui.likely.what" and shown["none"] is None


def test_the_review_of_the_label_screen_passes_the_level_the_version_used():
    assert "card.likely_level ?? null" in read_static("js", "components", "label", "label-review.js")


@needs_node
def test_a_level_from_a_target_says_its_cross_fitted_counts_or_that_they_came_from_its_own_images():
    accuracy = "{value: 0.9, low: 0.8, high: 0.95}"
    base = "source: 'target', target: 0.95, from_model: 3, n: 40, coverage: 0.5, measured: 80"
    apart = f"cross_fitted: {{counted: 'cross_fitted', n: 30, coverage: 0.4, accuracy: {accuracy}}}"
    few = "cross_fitted: {counted: 'cross_fitted', n: 3, coverage: 0.1, accuracy: null}"
    found = node_json(
        MODULE,
        "usedText",
        f"[usedText(4, {{{base}, accuracy: {accuracy}, {apart}}}, 'classification'),"
        f" usedText(4, {{{base}, accuracy: {accuracy}, {apart}}}, 'anomaly'),"
        f" usedText(4, {{{base}, accuracy: {accuracy}, {few}}}, 'classification'),"
        f" usedText(4, {{{base}, accuracy: {accuracy}, {few}}}, 'anomaly')]",
    )
    assert found == [
        "ui.likely.used_target_cross_fitted",
        "ui.likely.used_target_cross_fitted_anomaly",
        "ui.likely.used_target ui.likely.same_images ui.likely.apart_count",
        "ui.likely.used_target_anomaly ui.likely.same_images ui.likely.apart_count_anomaly",
    ]
    for language in ("en", "pt"):
        words = texts(language)
        for key in ("used_target_cross_fitted", "used_target_cross_fitted_anomaly", "same_images"):
            assert words[f"ui.likely.{key}"]
        for key in ("apart_count", "apart_count_anomaly"):
            assert "{cover}" in words[f"ui.likely.{key}"]


@needs_node
def test_a_target_reached_only_on_its_own_images_is_not_used_and_says_the_count_apart():
    base = "source: 'own', target: 0.9, from_model: 2, reason: 'unreachable_apart', level: null, measured: 36"
    apart = "cross_fitted: {counted: 'cross_fitted', n: 0, coverage: 0, right: 0, accuracy: null}"
    found = node_json(
        MODULE,
        "usedText",
        f"[usedText(11, {{{base}, {apart}}}, 'classification'), usedText(11, {{{base}, {apart}}}, 'anomaly')]",
    )
    assert found == ["ui.likely.used_unreachable_apart", "ui.likely.used_unreachable_apart_anomaly"]
    for language in ("en", "pt"):
        words = texts(language)
        for key in ("used_unreachable_apart", "used_unreachable_apart_anomaly"):
            assert "{cover}" in words[f"ui.likely.{key}"] and "{target}" in words[f"ui.likely.{key}"]


@needs_node
def test_a_fine_tune_with_too_few_checking_examples_counts_them_not_every_example():
    own = "{status: 'too_few_examples', min_support: 30, examples: 16, checking: true}"
    found = node_json(
        MODULE, "usedText", f"usedText(12, {{target: null, level: null}}, 'classification', {own})"
    )
    assert found == "ui.likely.none_few_checking"
    for language in ("en", "pt"):
        words = texts(language)["ui.likely.none_few_checking"]
        assert "{min}" in words and "{n}" in words


@needs_node
def test_a_kept_choice_repeats_the_counts_apart_the_preview_showed():
    choice = (
        "{n: 130, coverage: 1, measured: 130, accuracy: {value: 1, low: 0.97, high: 1},"
        " cross_fitted: {n: 130, coverage: 1, accuracy: {value: 0.992, low: 0.96, high: 1}}}"
    )
    found = node_json(
        MODULE,
        "choiceText",
        f"[choiceText(2, {choice}, 'classification'), choiceText(2, {choice}, 'anomaly'), choiceText(2, {choice}, 'classification', true),"
        " choiceText(2, {n: 4, coverage: 1, measured: 4, accuracy: {value: 1, low: 0.5, high: 1}}, 'classification')]",
    )
    assert found == [
        "ui.likely.chosen_apart",
        "ui.likely.chosen_apart_anomaly",
        "ui.likely.chosen_short_apart",
        "ui.likely.chosen",  # a choice made before the counts apart were kept
    ]
