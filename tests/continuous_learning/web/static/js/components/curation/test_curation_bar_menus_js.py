from tests.continuous_learning.web.page_helpers import needs_node, node_json

from continuous_learning.core.errors import texts


@needs_node
def test_a_bar_menu_item_that_changes_nothing_is_disabled_with_its_reason_and_says_how_many_change():
    # issue #1421 (action bar): "None has a suggestion.", "All are already kept to measure.", "3 of 10 change"
    code = """[
      selectionNotes({ count: 10, taught: 3, measure: 0, unlabeled: 7, suggested: 10 }),
      selectionNotes({ count: 4, taught: 0, measure: 4, unlabeled: 0 }),
      selectionNotes({ count: 4, taught: 0, measure: 1, unlabeled: 3, suggested: 0 }),
    ]"""
    module = ("components", "curation", "curation-bar-menus.js")
    some, kept, unlabeled = node_json(module, "selectionNotes", code)
    assert some["teach"] == {"disabled": True, "key": "ui.curation.bar.none_measure", "params": {}}
    assert some["measure"] == {
        "disabled": False,
        "key": "ui.curation.bar.some_change",
        "params": {"count": 3, "total": 10},
    }
    assert some["review"] is None and kept["teach"] is None
    assert kept["measure"]["key"] == "ui.curation.bar.all_measure" and kept["review"]["disabled"] is True
    assert unlabeled["measure"]["key"] == "ui.curation.bar.none_labeled"
    assert unlabeled["review"]["key"] == "ui.curation.bar.none_suggested"
    assert texts("pt")["ui.curation.bar.none_suggested"] == "Nenhuma tem sugestão."
    assert texts("en")["ui.curation.bar.some_change.other"] == "{count} of {total} change"
