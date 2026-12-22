from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("shell", "choice.js")


@needs_node
def test_an_image_is_ticked_when_it_is_chosen_or_the_whole_list_is():
    seen = dom_run(
        MODULE,
        """
const some = { every: false, chosen: new Set(["a"]) };
const all = { every: true, chosen: new Set() };
return [mod.isChosen(some, "a"), mod.isChosen(some, "b"), mod.isChosen(all, "b")];
""",
    )
    assert seen == [True, False, True]


@needs_node
def test_the_count_is_the_whole_list_while_every_image_is_chosen_else_the_ticked_ids():
    seen = dom_run(
        MODULE,
        """
const some = { every: false, chosen: new Set(["a", "b"]) };
const all = { every: true, chosen: new Set(["a"]) };
return [mod.chosenCount(some, 40), mod.chosenCount(all, 40)];
""",
    )
    assert seen == [2, 40]
