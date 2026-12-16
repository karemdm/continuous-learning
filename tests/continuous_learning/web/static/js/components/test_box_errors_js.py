from tests.continuous_learning.web.page_helpers import needs_node, node_json, read_static


@needs_node
def test_the_errors_view_asks_for_what_is_filtered_and_moves_with_j_and_k():
    names = "errorsQuery, countParts, moveWithKey, KINDS"
    state = "{threshold: null, classId: '', kinds: new Set(KINDS), sort: 'worst', offset: 0}"
    some = "{threshold: 0.5, classId: 'c1', kinds: new Set(['missed', 'extra']), sort: 'missed', offset: 50}"
    expression = (
        f"[errorsQuery({state}), errorsQuery({some}), countParts({{extra: 2, missed: 1, duplicate: 0}}),"
        " moveWithKey(3, 0, 'j'), moveWithKey(3, 2, 'ArrowRight'), moveWithKey(3, 1, 'k'),"
        " moveWithKey(0, 0, 'j'), moveWithKey(3, 1, 'x')]"
    )
    plain, filtered, parts, down, last, up, empty, other = node_json(
        ("components", "box-errors.js"), names, expression
    )
    assert plain == "sort=worst&offset=0&limit=50"
    assert filtered == "threshold=0.5&class_id=c1&kind=extra&kind=missed&sort=missed&offset=50&limit=50"
    assert parts == [{"kind": "extra", "count": 2}, {"kind": "missed", "count": 1}]
    assert (down, last, up, empty, other) == (1, 2, 0, None, None)


def test_the_errors_view_never_offers_to_promote_or_save_a_threshold():
    view = read_static("js", "components", "box-errors.js")
    assert "labels/promote" not in view and 'method: "POST"' not in view and "method:" not in view


def test_the_errors_view_loads_the_8_bit_view_of_each_image():
    view = read_static("js", "components", "box-errors.js")
    assert "/view`" in view and "/file`" not in view
