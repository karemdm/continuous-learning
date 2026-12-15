from tests.continuous_learning.web.page_helpers import needs_node, node_json, read_static


@needs_node
def test_a_class_name_is_cut_at_eighteen_characters_and_an_empty_list_names_its_classes():
    expression = """(() => ({
  cut: [shortName("Hail"), shortName("a".repeat(18)), shortName("b".repeat(19))],
}))()"""
    result = node_json(("components", "class-filter.js"), "shortName", expression)
    assert result["cut"] == ["Hail", "a" * 18, "b" * 18 + "…"]
    empty = read_static("js", "components", "review-empty.js")
    assert "classNames.length > 0" in empty and "ui.filter.show_all_classes" in empty
    bar = read_static("js", "components", "filter-bar.js")
    assert "createClassFilter" in bar and "chip-class" not in bar
