# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "example-chips.js")


@needs_node
def test_the_classes_of_a_run_are_listed_by_count_with_the_most_examples_first():
    shown = dom_run(
        MODULE,
        """
        const classes = [{ id: "a", name: "ant", color: "#111" }, { id: "b", name: "bee", color: "#222" },
          { id: "c", name: "cat", color: "#333" }];
        const list = mod.examplesList(classes, { a: 2, b: 9, c: 0 });
        return list.querySelectorAll(".class-chip").map((chip) => chip.textContent);
        """,
    )
    assert len(shown) == 2
    assert "bee" in shown[0] and "ant" in shown[1]


@needs_node
def test_past_twelve_classes_the_rest_fold_into_a_plus_n_popover():
    shown = dom_run(
        MODULE,
        """
        const classes = Array.from({ length: 14 }, (_, i) => ({ id: `c${i}`, name: `class ${i}`, color: "#123" }));
        const perClass = Object.fromEntries(classes.map((item, i) => [item.id, 20 - i]));
        const list = mod.examplesList(classes, perClass);
        const button = list.querySelector(".chips-more-button");
        const pop = list.querySelector(".chips-more-pop");
        return [list.children.length, button.textContent, pop.querySelectorAll(".class-chip").length, pop.hidden];
        """,
    )
    assert shown == [13, "+2", 2, True]
