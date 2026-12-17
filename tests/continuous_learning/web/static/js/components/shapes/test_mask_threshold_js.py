import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import STATIC_DIR, needs_node

MODULE = ("components", "shapes", "mask-threshold.js")
STORE_URL = json.dumps(STATIC_DIR.joinpath("js", "shell", "store.js").as_uri())

SETUP = """
const log = { changes: [], accepted: 0, batches: 0, levels: [] };
const make = () => mod.createMaskThreshold({
  projectId: "p1",
  onChange: (value) => log.changes.push(value),
  onAcceptAll: () => { log.accepted += 1; },
  onBatch: () => { log.batches += 1; },
  onLevels: (levels) => log.levels.push([...levels]),
});
const bar = make();
const tally = (shown, total, acceptable) => bar.setTally({ shown, total, acceptable });
const slide = (value) => {
  const slider = bar.element.querySelector(".threshold-range");
  slider.value = String(value);
  slider.dispatchEvent(new Event("input", { bubbles: true }));
  return slider;
};
"""


def run(body: str) -> object:
    return dom_run(MODULE, SETUP + body)


@needs_node
def test_the_bar_stays_hidden_until_there_are_suggestions_and_without_scores_it_says_so():
    found = run("""
    const empty = bar.element.hidden;
    tally(2, 3, 1);
    const note = bar.element.querySelector(".threshold-note");
    return [empty, bar.element.hidden, note.hidden, note.textContent,
      bar.element.querySelector(".threshold-line").hidden, bar.value(), [...bar.levels()]];
    """)
    assert found == [True, False, False, "ui.maskreview.no_scores", True, 0, ["likely", "uncertain"]]


@needs_node
def test_with_scores_the_steps_are_the_scores_of_the_image_and_the_slider_picks_a_cutoff():
    found = run("""
    bar.setScored(true);
    tally(3, 3, 2);
    bar.setScores([0.4, 0.8, 0.4]);
    const slider = bar.element.querySelector(".threshold-range");
    const steps = [slider.getAttribute("max"), slider.disabled, bar.value()];
    slide(0);
    const best = [bar.value(), log.changes.at(-1)];
    slide(2);
    return [steps, best, bar.value(), log.changes, slider.value];
    """)
    assert found == [["2", False, 0], [0.8, 0.8], 0, [0.8, 0], "2"]


@needs_node
def test_the_cutoffs_of_the_scope_replace_the_scores_of_the_image_and_the_place_is_kept_per_project():
    found = run(f"""
    const {{ writeSetting }} = await import({STORE_URL});
    writeSetting("mask_threshold_p1", "2");
    bar.setScored(true);
    tally(1, 3, 1);
    bar.setSteps([0, 0.3, 0.6]);
    const placed = bar.value();
    bar.setScores([0.1, 0.2]);
    const slider = bar.element.querySelector(".threshold-range");
    const unchanged = [bar.value(), slider.getAttribute("max")];
    slide(2);
    const saved = (await import({STORE_URL})).readSetting("mask_threshold_p1");
    return [placed, unchanged, bar.value(), saved];
    """)
    assert found == [0.6, [0.6, "2"], 0, "0"]


@needs_node
def test_accept_all_asks_first_and_sends_nothing_until_the_person_accepts():
    found = run("""
    tally(2, 2, 0);
    const accept = bar.element.querySelector(".threshold-accept");
    const off = [accept.disabled, accept.getAttribute("aria-disabled")];
    bar.askAcceptAll();
    const refused = bar.asking();
    tally(2, 2, 2);
    accept.click();
    const ask = bar.element.querySelector(".threshold-ask");
    const open = [bar.asking(), ask.hidden, ask.querySelector(".threshold-ask-text").textContent];
    ask.querySelector(".btn-primary").click();
    return [off, refused, open, log.accepted, bar.asking(), ask.hidden];
    """)
    assert found == [
        [True, "true"],
        False,
        [True, False, "ui.maskreview.accept_all.ask"],
        1,
        False,
        True,
    ]


@needs_node
def test_closing_the_question_or_pressing_escape_sends_nothing_and_returns_the_focus():
    found = run("""
    tally(2, 2, 2);
    const accept = bar.element.querySelector(".threshold-accept");
    const ask = bar.element.querySelector(".threshold-ask");
    accept.click();
    ask.querySelector(".btn-secondary").click();
    const closed = [bar.asking(), document.activeElement === accept];
    accept.click();
    ask.dispatchEvent(Object.assign(new Event("keydown", { bubbles: true }), { key: "Escape" }));
    const escaped = [bar.asking(), log.accepted];
    accept.click();
    tally(2, 2, 0);
    return [closed, escaped, bar.asking()];
    """)
    assert found == [[False, True], [False, 0], False]


@needs_node
def test_the_level_toggles_keep_one_level_on_tell_the_screen_and_are_kept_for_the_project():
    found = run("""
    bar.setScored(true);
    tally(1, 1, 1);
    const [likely, uncertain] = bar.element.querySelectorAll(".threshold-level");
    likely.click();
    const on = (button) => button.getAttribute("aria-pressed");
    const afterOne = [[...bar.levels()], on(likely), on(uncertain)];
    uncertain.click();
    const refused = [[...bar.levels()], log.levels.length];
    const later = make();
    later.setScored(true);
    return [afterOne, refused, [...later.levels()], log.levels];
    """)
    assert found == [[["uncertain"], "false", "true"], [["uncertain"], 1], ["uncertain"], [["uncertain"]]]


@needs_node
def test_the_batch_button_follows_the_count_and_a_batch_alone_still_shows_the_bar():
    found = run("""
    tally(0, 0, 0);
    const batch = bar.element.querySelector(".threshold-batch");
    const none = [bar.element.hidden, batch.disabled];
    bar.setBatch(4);
    batch.click();
    const only = bar.element.classList.contains("is-batch-only");
    return [none, bar.element.hidden, only, batch.disabled, log.batches];
    """)
    assert found == [[True, True], False, True, False, 1]


@needs_node
def test_show_more_appears_when_every_suggestion_is_hidden_and_goes_to_the_lowest_cutoff():
    found = run("""
    bar.setScored(true);
    bar.setScores([0.5]);
    tally(0, 3, 0);
    const more = bar.element.querySelector(".btn-link");
    const count = bar.element.querySelector(".threshold-count").textContent;
    const shown = more.hidden;
    slide(0);
    more.click();
    return [shown, count, bar.value(), log.changes.at(-1), [...bar.levels()]];
    """)
    assert found == [False, "ui.maskreview.threshold.hidden", 0, 0, ["likely", "uncertain"]]


@needs_node
def test_step_moves_one_cutoff_with_scores_stops_at_the_ends_and_does_nothing_without_scores():
    found = run("""
    bar.step(-1);
    const unscored = [bar.value(), log.changes.length];
    bar.setScored(true);
    tally(3, 3, 2);
    bar.setScores([0.4, 0.6, 0.8]);
    const slider = bar.element.querySelector(".threshold-range");
    const seen = [[bar.value(), slider.value]];
    for (const direction of [-1, -1, -1, -1, 1, 1, 1, 1]) {
      bar.step(direction);
      seen.push([bar.value(), slider.value]);
    }
    return [unscored, seen, log.changes];
    """)
    assert found == [
        [0, 0],
        [
            [0, "3"],
            [0.4, "2"],
            [0.6, "1"],
            [0.8, "0"],
            [0.8, "0"],
            [0.6, "1"],
            [0.4, "2"],
            [0, "3"],
            [0, "3"],
        ],
        [0.4, 0.6, 0.8, 0.8, 0.6, 0.4, 0, 0],
    ]
