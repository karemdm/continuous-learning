from tests.continuous_learning.web.page_helpers import needs_node, node_json


@needs_node
def test_the_progress_is_counted_against_all_the_images():
    expression = "[progressFraction(59, 128), progressFraction(5, 0), progressFraction(9, 4)]"
    assert node_json(("shell", "progress.js"), "progressFraction", expression) == [59 / 128, 0, 1]


@needs_node
def test_the_labeled_images_count_against_the_work_and_the_ones_kept_to_measure_come_apart():
    expression = "[labeledSummary(132, 20, 40), labeledSummary(60, 60, 0), labeledSummary(36, 0, 36)]"
    assert node_json(("shell", "progress.js"), "labeledSummary", expression) == [
        "ui.label.progress.text · ui.data.count.references",
        "ui.label.progress.text",
        "ui.data.count.references",  # every image kept to measure: no "0 of 0 labeled (0%)"
    ]


@needs_node
def test_a_labeled_cell_is_the_short_count_unless_nothing_is_left_to_label():
    expression = "[labeledShort(132, 20, 40), labeledShort(36, 0, 36)]"
    assert node_json(("shell", "progress.js"), "labeledShort", expression) == [
        "ui.projects.labeled_cell",
        "ui.data.count.references",
    ]
