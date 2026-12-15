from tests.continuous_learning.web.page_helpers import needs_node, node_json, read_label_screen


@needs_node
def test_the_accept_key_never_starts_a_class_search_even_before_the_suggestion_is_there():
    expression = (
        '[isAcceptKey({code: "KeyA", key: "a", shiftKey: false}),'
        ' isAcceptKey({code: "KeyA", key: "A", shiftKey: true}),'
        ' isAcceptKey({code: "KeyS", key: "s", shiftKey: false})]'
    )
    assert node_json(("components", "label", "label-helpers.js"), "isAcceptKey", expression) == [
        True,
        False,
        False,
    ]
    script = read_label_screen()
    # A matches whatever the suggestion is doing and comes before the letters that open the search
    assert '{ ...pageKey("label.accept"), description' in script
    assert script.index('pageKey("label.accept")') < script.index("match: isLetter")
