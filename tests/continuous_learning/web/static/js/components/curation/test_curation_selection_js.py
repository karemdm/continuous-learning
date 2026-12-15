from tests.continuous_learning.web.page_helpers import needs_node, node_json


@needs_node
def test_a_selection_of_curation_keeps_the_order_it_was_made_in():
    # issue #1331: a search by text gives the images best first; the server keeps them in the project's order
    kept = node_json(
        ("components", "curation", "curation-selection.js"),
        "keptInOrder",
        'keptInOrder(["c", "a", "x", "b"], ["a", "b", "c"])',
    )
    assert kept == ["c", "a", "b"]
