from tests.continuous_learning.web.page_helpers import needs_node, node_json


@needs_node
def test_count_tags_counts_each_tag_once_per_image_whatever_its_case():
    expression = 'countTags([{tags: ["Night", "b"]}, {tags: ["night"]}, {}])'
    assert node_json(("components", "tag-editor.js"), "countTags", expression) == [
        {"name": "b", "count": 1},
        {"name": "Night", "count": 2},
    ]
