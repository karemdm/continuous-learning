from tests.continuous_learning.web.page_helpers import needs_node, node_json


@needs_node
def test_the_progress_is_counted_against_all_the_images():
    expression = "[progressFraction(59, 128), progressFraction(5, 0), progressFraction(9, 4)]"
    assert node_json(("shell", "progress.js"), "progressFraction", expression) == [59 / 128, 0, 1]


@needs_node
def test_labeled_images_that_only_measure_are_said_in_one_sentence():
    expression = "[labeledSummary(60, 30, 30), labeledSummary(100, 30, 30), labeledSummary(60, 60, 0)]"
    assert node_json(("shell", "progress.js"), "labeledSummary", expression) == [
        "ui.labeled.summary.all",
        "ui.labeled.summary.part",
        None,
    ]
