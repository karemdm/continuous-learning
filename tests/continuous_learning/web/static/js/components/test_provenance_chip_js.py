# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node, read_label_screen, read_static


@needs_node
def test_the_anomaly_suggestion_chip_says_the_side_first():
    shown = dom_run(
        ("components", "provenance-chip.js"),
        """
        const crack = { name: "Crack", color: "#ff0000" };
        const normal = { name: "Normal", color: "#00ff00", reserved: true };
        const name = (chip) => chip.querySelector(".suggest-name").textContent;
        return [name(mod.suggestionChip(crack, "likely", "", [], true)), name(mod.suggestionChip(normal, "uncertain", "", [], true)),
          name(mod.suggestionChip(crack, "likely")), mod.suggestionText(crack, "likely", [], true)];
        """,
    )
    assert shown == ["ui.learn.suggestion.abnormal", "Normal", "Crack", "ui.learn.suggestion.is"]


def test_the_label_screen_and_the_info_tab_pass_the_anomaly_type_to_the_chip():
    screen = read_label_screen()
    assert "rejected, s.project.type === ANOMALY)" in screen
    assert "anomaly: s.project.type === ANOMALY" in screen
    assert "suggestion.anomaly === true" in read_static("js", "components", "label", "label-info.js")


@needs_node
def test_the_chip_of_a_set_names_every_class_and_a_dont_know_set_names_none():
    shown = dom_run(
        ("components", "provenance-chip.js"),
        """
        const set = [{ name: "Sky", color: "#0af" }, { name: "Tree", color: "#0f0" }];
        const chip = mod.setSuggestionChip(set, "likely");
        const unknown = mod.setSuggestionChip(set, "dont_know");
        return [chip.querySelector(".suggest-name").textContent, chip.querySelectorAll(".class-swatch").length,
          unknown.querySelector(".suggest-name")];
        """,
    )
    assert shown == ["Sky, Tree", 2, None]


@needs_node
def test_the_score_sits_beside_the_level_and_its_tooltip_says_it_is_not_a_probability():
    shown = dom_run(
        ("components", "provenance-chip.js"),
        """
        const crack = { name: "Crack", color: "#ff0000" };
        const words = (score) => {
          const chip = mod.addScore(mod.suggestionChip(crack, "likely"), score);
          const level = chip.querySelector(".suggest-level");
          const parts = [...level.querySelectorAll(".suggest-score, .suggest-threshold")].map((part) => part.textContent);
          return [parts.length ? parts.join(" | ") : null, chip.title];
        };
        return [words({ value: 0.823 }), words({ value: null }), words({ value: 0.73, threshold: 0.5, anomaly: true }),
          words({ value: 0.2, threshold: null, anomaly: true }), words(null)];
        """,
    )
    said = "ui.learn.suggestion.is"
    assert shown == [
        ["0.82", f"{said}. ui.learn.score.said"],
        ["—", f"{said}. ui.learn.score.said_none"],
        ["ui.learn.score.anomaly_short | ui.learn.score.threshold", f"{said}. ui.learn.score.said_anomaly"],
        ["—", f"{said}. ui.learn.score.said_no_threshold"],
        [None, said],  # an image kept to measure: no score at all
    ]
