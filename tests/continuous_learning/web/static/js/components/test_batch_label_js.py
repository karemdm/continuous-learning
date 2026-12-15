from tests.continuous_learning.web.page_helpers import read_static


def test_a_batch_label_clears_the_selection_so_the_next_batch_holds_only_what_is_selected_next():
    script = read_static("js", "components", "batch-label.js")
    labelled = script[script.index("if (updated.length > 0) {") :]
    labelled = labelled[: labelled.index("showToast(")]
    # an image labelled in one batch must never ride along, unseen, into the next one
    assert "grid.setLabels(updated" in labelled and "grid.clearSelection();" in labelled
