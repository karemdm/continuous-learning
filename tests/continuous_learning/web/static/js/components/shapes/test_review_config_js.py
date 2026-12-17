from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "shapes", "review-config.js")


@needs_node
def test_the_fill_is_drawn_on_a_picture_of_a_fixed_longest_side():
    found = dom_run(MODULE, "return [mod.FILL_PX, Number.isInteger(mod.FILL_PX)];")
    assert found == [1024, True]


@needs_node
def test_the_selected_suggestion_is_filled_more_strongly_than_the_others_and_both_stay_see_through():
    found = dom_run(MODULE, "return [mod.FILL_ALPHA, mod.FILL_ALPHA_SELECTED];")
    plain, selected = found
    assert 0 < plain < selected < 1


@needs_node
def test_the_levels_are_likely_then_uncertain_with_no_repeats():
    found = dom_run(MODULE, "return [mod.LEVELS, new Set(mod.LEVELS).size];")
    assert found == [["likely", "uncertain"], 2]


@needs_node
def test_each_kind_of_suggestion_has_its_own_word_key():
    found = dom_run(
        MODULE,
        "return [Object.keys(mod.KIND_WORDS), Object.values(mod.KIND_WORDS)];",
    )
    kinds, words = found
    assert kinds == ["mask", "region"]
    assert len(set(words)) == 2 and all(word.startswith("ui.maskreview.kind.") for word in words)
