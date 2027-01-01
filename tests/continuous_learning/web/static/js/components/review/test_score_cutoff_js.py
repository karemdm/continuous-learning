# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "review", "score-cutoff.js")

BAR = """
const above = [];
let typed = 0;
const s = { slider: document.createElement("input"), steps: [0, 0.3, 0.6], place: 1, onAbove: (score) => above.push(score) };
mod.buildCutoff(s, () => { typed += 1; });
"""


@needs_node
def test_a_typed_score_takes_either_decimal_mark_and_only_from_zero_to_one():
    found = dom_run(
        MODULE,
        """
        return [["0,25", ".25", "1", " 0.6 ", "", "1.2", "-0.1", "abc", "50%"].map((text) => mod.parseCutoff(text)),
          [0, 0.29, 0.3, 0.95].map((value) => mod.placeOf([0, 0.3, 0.6], value))];
        """,
    )
    assert found == [[0.25, 0.25, 1, 0.6, None, None, None, None, None], [0, 0, 1, 2]]


@needs_node
def test_the_field_shows_the_score_of_the_step_and_a_typed_one_sits_between_steps_until_the_slider_moves():
    found = dom_run(
        MODULE,
        BAR
        + """
        mod.paintCutoff(s, true);
        const before = s.cutoff.value;
        s.cutoff.value = "0,45";
        s.cutoff.dispatchEvent(new Event("change"));
        const between = [mod.cutoffOf(s), s.place, typed, s.cutoff.value];
        s.cutoff.value = "nope";
        s.cutoff.dispatchEvent(new Event("change"));
        const kept = [mod.cutoffOf(s), typed, s.cutoff.value];
        s.cutoff.value = "0.6";
        s.cutoff.dispatchEvent(new Event("change"));
        return { before, between, kept, step: [mod.cutoffOf(s), s.typed, s.place] };
        """,
    )
    assert found["before"] == "0.30"
    assert found["between"] == [0.45, 1, 1, "0.45"]  # the slider stays at the step below it
    assert found["kept"] == [0.45, 1, "0.45"]  # not a score: the one there is written back
    assert found["step"] == [0.6, None, 2]  # a typed step is that step


@needs_node
def test_the_mark_of_likely_and_accept_all_above_follow_the_score_and_the_scope():
    found = dom_run(
        MODULE,
        BAR
        + """
        mod.paintCutoff(s, true);
        const empty = [s.above.hidden, s.likelyMark.hidden];
        mod.setCutoffInfo(s, { count: 4, likelyFrom: 0.5 });
        mod.paintCutoff(s, true);
        const shown = { above: [s.above.hidden, s.above.textContent], mark: [s.likelyMark.hidden, s.likelyMark.style.getPropertyValue("--at")],
          title: s.cutoff.title };
        s.above.click();
        s.place = 0;
        mod.paintCutoff(s, true);
        const atZero = s.above.hidden;
        s.place = 1;
        mod.paintCutoff(s, false);
        return { empty, shown, above, atZero, off: [s.above.hidden, s.likelyMark.hidden, s.cutoff.disabled] };
        """,
    )
    assert found["empty"] == [True, True]  # nothing in the scope, no version that calls Likely
    assert found["shown"]["above"] == [False, "ui.likelybatch.above"]
    assert found["shown"]["mark"] == [False, "0"]  # Likely starts at the highest step: the left end
    assert found["shown"]["title"] == "ui.threshold.score.help ui.threshold.score.likely"
    assert found["above"] == [0.3]
    assert found["atZero"] is True  # "above 0" would be every suggestion
    assert found["off"] == [True, True, True]


@needs_node
def test_a_step_is_never_above_its_score_and_the_text_is_the_exact_cutoff():
    found = dom_run(
        MODULE,
        """
        return [[0.87626, 0.88585, 0.29, 0.58, 0.009, 1].map((score) => mod.stepBelow(score)),
          Array.from({ length: 1001 }, (_, index) => index / 1000).every((score) => mod.stepBelow(score) <= score),
          [0.88, 0.885, 0.8858, 0].map((value) => mod.cutoffText(value)),
          ["0,88585", "0.9"].map((text) => mod.parseCutoff(text))];
        """,
    )
    assert found[0] == [0.87, 0.88, 0.29, 0.58, 0, 1]
    assert found[1] is True
    assert found[2] == ["0.88", "0.885", "0.8858", "0.00"]  # every decimal the cutoff has, two at least
    assert found[3] == [0.8858, 0.9]  # a fifth decimal is cut, never rounded up


@needs_node
def test_a_typed_score_is_kept_in_the_browser_and_comes_back_with_the_steps():
    found = dom_run(
        MODULE,
        BAR
        + """
        s.key = "cut_p1";
        s.cutoff.value = "0,45";
        s.cutoff.dispatchEvent(new Event("change"));
        mod.saveCutoff(s);
        const back = { slider: document.createElement("input"), key: "cut_p1", steps: [0, 0.3, 0.6], place: 0, typed: 0.6 };
        mod.restoreCutoff(back);
        const kept = [mod.cutoffOf(back), back.place, back.typed];
        back.steps = [0, 0.2, 0.45];
        mod.restoreCutoff(back);
        const onStep = [mod.cutoffOf(back), back.place, back.typed];
        s.typed = null;
        s.place = 2;
        mod.saveCutoff(s);
        mod.restoreCutoff(back);
        return { kept, onStep, step: [mod.cutoffOf(back), back.place, back.typed] };
        """,
    )
    assert found["kept"] == [0.45, 1, 0.45]  # back between the steps, not on the step below
    assert found["onStep"] == [0.45, 2, None]  # now one of the steps: that step
    assert found["step"] == [0.45, 2, None]  # no typed score: the place of the slider


@needs_node
def test_the_typed_score_is_kept_per_version_so_another_version_starts_from_the_lowest_step():
    found = dom_run(
        MODULE,
        """
        mod.saveCutoff({ key: "k", place: 2, typed: 0.45, model: 3 });
        const other = { key: "k", steps: [0, 0.3, 0.6], model: 4 };
        mod.restoreCutoff(other);
        const same = { key: "k", steps: [0, 0.3, 0.6], model: 3 };
        mod.restoreCutoff(same);
        return [[other.place, other.typed], [same.place, same.typed]];
        """,
    )
    assert found == [[0, None], [1, 0.45]]
