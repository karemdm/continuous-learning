from tests.continuous_learning.web.page_helpers import needs_node, node_json


@needs_node
def test_the_progress_is_counted_against_all_the_images():
    expression = "[progressFraction(59, 128), progressFraction(5, 0), progressFraction(9, 4)]"
    assert node_json(("shell", "progress.js"), "progressFraction", expression) == [59 / 128, 0, 1]
