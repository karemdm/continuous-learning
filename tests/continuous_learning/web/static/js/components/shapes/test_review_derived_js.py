from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "shapes", "review-derived.js")

SETUP = """
const state = (over = {}) => ({
  found: { provides_scores: true }, threshold: 0, levels: new Set(["likely", "uncertain"]),
  hiddenIds: new Set(), edits: new Map(), items: [], ...over,
});
const item = (id, score, level = "likely", extra = {}) => ({ id, score, level, class_id: "c1", ...extra });
"""


@needs_node
def test_scored_is_true_only_when_the_answer_says_it_provides_scores():
    found = dom_run(
        MODULE,
        SETUP
        + """
return [
  mod.scored(state()),
  mod.scored(state({ found: { provides_scores: false } })),
  mod.scored(state({ found: {} })),
  mod.scored(state({ found: null })),
];
""",
    )
    assert found == [True, False, False, False]


@needs_node
def test_without_scores_every_suggestion_is_shown_whatever_its_score_or_level():
    found = dom_run(
        MODULE,
        SETUP
        + """
const s = state({ found: { provides_scores: false }, threshold: 0.9, levels: new Set() });
return mod.shown(s, item("a", 0.1, "uncertain"));
""",
    )
    assert found is True


@needs_node
def test_with_scores_a_suggestion_needs_the_threshold_and_a_level_that_is_on():
    found = dom_run(
        MODULE,
        SETUP
        + """
const s = state({ threshold: 0.5, levels: new Set(["likely"]) });
return [
  mod.shown(s, item("a", 0.5)),
  mod.shown(s, item("b", 0.49)),
  mod.shown(s, item("c", 0.9, "uncertain")),
  mod.shown(s, { id: "d", level: "likely" }),
  mod.shown(state({ threshold: 0 }), { id: "e", level: "likely" }),
];
""",
    )
    assert found == [True, False, False, True, True]  # no score (kept to measure): the slider lets it pass


@needs_node
def test_waiting_leaves_out_the_suggestions_on_their_way_and_the_ones_not_shown():
    found = dom_run(
        MODULE,
        SETUP
        + """
const s = state({ threshold: 0.4, items: [
  item("a", 0.9), item("b", 0.8, "likely", { pending: true }), item("c", 0.1), item("d", 0.6) ] });
return mod.waiting(s).map((entry) => entry.id);
""",
    )
    assert found == ["a", "d"]


@needs_node
def test_visible_also_hides_the_suggestions_the_class_filter_put_aside():
    found = dom_run(
        MODULE,
        SETUP
        + """
const s = state({ hiddenIds: new Set(["a"]) });
return [mod.visible(s, item("a", 0.9)), mod.visible(s, item("b", 0.9)), mod.visible(s, item("c", 0))];
""",
    )
    assert found == [False, True, True]


@needs_node
def test_reachable_keeps_what_is_waiting_and_visible_in_review_order():
    found = dom_run(
        MODULE,
        SETUP
        + """
const s = state({ hiddenIds: new Set(["b"]), items: [
  item("a", 0.9), item("b", 0.9), item("c", 0.9, "likely", { pending: true }), item("d", 0.8) ] });
return [mod.reachable(s).map((entry) => entry.id), mod.waiting(s).map((entry) => entry.id)];
""",
    )
    assert found == [["a", "d"], ["a", "b", "d"]]


@needs_node
def test_the_class_of_a_suggestion_is_the_one_the_person_chose_else_the_suggested_one():
    found = dom_run(
        MODULE,
        SETUP
        + """
const s = state({ edits: new Map([["a", "c2"]]) });
return [mod.classIdOf(s, item("a", 1)), mod.classIdOf(s, item("b", 1))];
""",
    )
    assert found == ["c2", "c1"]
