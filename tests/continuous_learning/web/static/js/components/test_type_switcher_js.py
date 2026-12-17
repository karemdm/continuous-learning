# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node


@needs_node
def test_the_type_switcher_shows_only_from_two_types():
    shown = dom_run(
        ("components", "type-switcher.js"),
        """
        const build = (ids) => mod.createTypeSwitcher({ projectId: "p1", types: ids.map((id) => ({ id })), current: ids[0], onChange: () => {} });
        return [build(["classification"]).hidden, build(["classification", "detection"]).hidden, mod.needsSwitcher([]), mod.needsSwitcher([{}, {}, {}])];
        """,
    )
    assert shown == [True, False, False, True]
