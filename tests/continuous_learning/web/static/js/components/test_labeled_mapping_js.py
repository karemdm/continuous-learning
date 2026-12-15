from tests.continuous_learning.web.page_helpers import needs_node, node_json, read_labeled_dialog, read_static

from continuous_learning.core.errors import texts


@needs_node
def test_a_name_with_no_class_picked_is_not_counted_as_labelled_and_blocks_the_import():
    expression = (
        "summarize([{name: 'a', images: 3}, {name: 'b', images: 2}], new Map(["
        "['a', {action: 'existing', classId: null, newName: 'a'}], "
        "['b', {action: 'existing', classId: 'c1', newName: 'b'}]]), [{id: 'c1', name: 'Normal'}])"
    )
    total = node_json(("components", "labeled-mapping.js"), "summarize", expression)
    assert (total["labelled"], total["unassigned"], total["ignored"]) == (2, 3, 0)
    dialog = read_labeled_dialog()
    assert "sum.unassigned > 0" in dialog and 'return t("ui.labeled.unassigned")' in dialog


def test_the_split_line_of_an_import_counts_the_images_the_apply_draws_and_agrees_in_number():
    """Boxes and shapes split from the sets of classes, as the apply does; 1 image is singular (#882)."""
    mapping = read_static("js", "components", "labeled-mapping.js")
    assert "classSets: (sets) => classSets(s.groups, s.choices, s.classes, sets)," in mapping
    preview = read_static("js", "components", "boxes", "boxes-dialog-preview.js")
    assert "s.purpose.paint(split.totals, Infinity, null, split.sets);" in preview
    purpose = read_static("js", "components", "labeled-purpose.js")
    assert 't("ui.labeled.purpose.keep_count", { count: split.reference })' in purpose
    for lang in ("en", "pt"):
        words = texts(lang)
        assert words["ui.labeled.purpose.keep_count.one"] != words["ui.labeled.purpose.keep_count.other"]
        assert words["ui.labeled.purpose.teach_count.one"] != words["ui.labeled.purpose.teach_count.other"]
