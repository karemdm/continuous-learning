from tests.continuous_learning.web.page_helpers import needs_node, node_run

MODULE = ("components", "verdict-text.js")


@needs_node
def test_every_verdict_of_a_comparison_has_its_own_text_key():
    verdicts = node_run(MODULE, "return mod.VERDICT_TEXT;")
    assert set(verdicts) == {"better", "no_clear_difference", "worse", "not_enough_data", "not_compared"}
    assert all(key == f"ui.models.verdict.{name}" for name, key in verdicts.items())
