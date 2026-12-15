from tests.continuous_learning.web.page_helpers import needs_node, node_json


@needs_node
def test_the_file_name_search_asks_for_the_trimmed_text_and_nothing_when_blank():
    expression = "[searchQuery(''), searchQuery('   '), searchQuery('  IMG_01 '), SEARCH_MAX]"
    result = node_json(("components", "image-search.js"), "searchQuery, SEARCH_MAX", expression)
    assert result == [{}, {}, {"q": "IMG_01"}, 200]
