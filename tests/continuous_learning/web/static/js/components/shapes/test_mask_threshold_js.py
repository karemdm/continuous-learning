import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import STATIC_DIR, needs_node

MODULE = ("components", "shapes", "mask-threshold.js")
STORE_URL = json.dumps(STATIC_DIR.joinpath("js", "shell", "store.js").as_uri())

SETUP = """
const log = { changes: [], accepted: 0, batches: 0 };
let complete = false;
const make = () => mod.createMaskThreshold({
  projectId: "p1",
  onChange: (value) => log.changes.push(value),
  onAcceptAll: () => { log.accepted += 1; },
  onBatch: () => { log.batches += 1; },
  isComplete: () => complete,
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
    tally(0, 2, 0);
    const off = [".threshold-accept", ".threshold-level"].map((name) => bar.element.querySelector(name));
    bar.askAcceptAll();
    const refused = bar.asking();
    tally(2, 2, 0);  // Uncertain ones shown: the slider decides, not the level
    bar.askAcceptAll();
    const ask = bar.element.querySelector(".threshold-ask");
    const open = [bar.asking(), ask.hidden, ask.querySelector(".threshold-ask-text").textContent];
    ask.querySelector(".btn-primary").click();
    return [off, refused, open, log.accepted, bar.asking(), ask.hidden];
    """)
    assert found == [
        [None, None],  # Shift+A only: no button per image and no level toggles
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
    const image = document.createElement("div");
    image.tabIndex = 0;
    document.body.append(image);
    const ask = bar.element.querySelector(".threshold-ask");
    image.focus();
    bar.askAcceptAll();
    ask.querySelector(".btn-secondary").click();
    const closed = [bar.asking(), document.activeElement === image];
    bar.askAcceptAll();
    ask.dispatchEvent(Object.assign(new Event("keydown", { bubbles: true }), { key: "Escape" }));
    const escaped = [bar.asking(), log.accepted];
    bar.askAcceptAll();
    tally(0, 2, 0);
    return [closed, escaped, bar.asking()];
    """)
    assert found == [[False, True], [False, 0], False]


@needs_node
def test_the_batch_button_follows_the_count_and_a_batch_alone_still_shows_the_bar():
    found = run("""
    tally(0, 0, 0);
    const batch = bar.element.querySelector(".threshold-batch");
    const none = [bar.element.hidden, batch.hidden];
    bar.setBatch(4);
    batch.click();
    const only = bar.element.classList.contains("is-batch-only");
    return [none, bar.element.hidden, only, batch.hidden, batch.textContent, log.batches];
    """)
    assert found == [[True, True], False, True, False, "ui.likelybatch.button.project", 1]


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


@needs_node
def test_the_note_names_the_version_of_the_suggestions_when_it_is_not_the_one_of_the_header():
    found = run("""
    tally(1, 2, 0);
    const note = bar.element.querySelector(".threshold-note");
    bar.setScored(true);
    const quiet = note.hidden;
    bar.setSource(1);
    const named = [note.hidden, note.textContent];
    bar.setScored(false);
    const both = note.textContent;
    bar.setSource(null);
    return [quiet, named, both, note.textContent];
    """)
    assert found == [
        True,
        [False, "ui.maskreview.source"],
        "ui.maskreview.source ui.maskreview.no_scores",
        "ui.maskreview.no_scores",
    ]


@needs_node
def test_the_reason_no_suggestion_can_be_likely_follows_the_calibration_of_the_version():
    found = run("""
    tally(2, 3, 0);
    const why = () => bar.element.querySelector(".threshold-why");
    const reason = bar.element.querySelector(".threshold-reason");
    const info = bar.element.querySelector(".threshold-info");
    const say = (likely) => {
      bar.setBatch(0, likely);
      return [why().textContent, reason.textContent, info.hidden];
    };
    return [
      say(null),
      say({ status: "calibrated" }),
      say({ status: "too_few_examples", more_images: 5, images_left: 20 }),
      say({ status: "too_few_examples", more_images: 50, images_left: 20 }),
      say({ status: "too_few_examples", more_images: null, images_left: 0 }),
      say({ status: "too_few_examples", more_images: null, images_left: 26, wrong_too_often: true }),
      say({ status: "unreachable", more_images: null, images_left: 0 }),
    ];
    """)
    # a long reason is one short line in the bar and whole behind its "?"; none to accept needs no "?"
    lead = "ui.maskreview.likely.none"
    assert found == [
        ["ui.maskreview.accept_all.none", "", True],
        ["ui.maskreview.accept_all.none", "", True],
        [lead, "ui.maskreview.likely.more", False],
        [lead, "ui.maskreview.likely.beyond", False],
        [lead, "ui.maskreview.likely.too_few", False],
        [lead, "ui.maskreview.likely.unreachable", False],  # too few, but its best masks are wrong too often
        [lead, "ui.maskreview.likely.unreachable", False],
    ]


@needs_node
def test_the_bar_keeps_its_place_and_says_every_suggestion_is_answered_until_the_image_changes():
    found = run("""
    const count = bar.element.querySelector(".threshold-count");
    tally(0, 0, 0);
    const gone = bar.element.hidden;
    bar.reserve(true);
    tally(0, 0, 0);
    const why = bar.element.querySelector(".threshold-why");
    const answered = bar.element.classList.contains("is-answered");
    const kept = [bar.element.hidden, answered, count.textContent, why.hidden];
    complete = true;
    bar.refresh();
    return { gone, kept, done: count.textContent };
    """)
    assert found == {
        "gone": True,
        "kept": [False, True, "ui.maskreview.threshold.answered", True],  # one line, not two
        "done": "ui.maskreview.threshold.answered_done",
    }


@needs_node
def test_hard_masks_have_no_score_to_type_and_no_accept_all_above():
    found = run(
        """
        bar.setScored(false);
        bar.setSteps([0, 0.4, 0.8]);
        bar.setCutoffInfo({ count: 5, likelyFrom: 0.8 });
        tally(2, 2, 0);
        const field = bar.element.querySelector(".threshold-score");
        const off = [field.disabled, bar.element.querySelector(".threshold-above").hidden, bar.value()];
        bar.setScored(true);
        field.value = "0,5";
        field.dispatchEvent(new Event("change"));
        return { off, on: [field.disabled, bar.value(), log.changes.at(-1)] };
        """
    )
    assert found == {"off": [True, True, 0], "on": [False, 0.5, 0.5]}
