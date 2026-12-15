import json

from tests.continuous_learning.web.page_helpers import needs_node, node_json, read_static

from continuous_learning.web.pages import STATIC_DIR


@needs_node
def test_the_share_to_keep_names_the_classes_that_would_be_too_few_to_measure():
    names = '{c1: "circle", c2: "square"}'
    expression = (
        "[shareSummary({images: 9, per_class: {c2: 3, c1: 3}, kept: {c1: 3, c2: 12, c3: 0}, floor: 10},"
        f" {names}).short, shareSummary({{images: 3, per_class: {{c1: 3}}, kept: {{c1: 3}}, floor: null}},"
        f" {names}).short,"
        f" shareSummary({{images: 0, per_class: {{}}, kept: {{}}, floor: 10}}, {names}).short]"
    )
    summaries = node_json(("components", "reserve-dialog.js"), "shareSummary", expression)
    # a class below the floor is named; one that reaches it, or keeps nothing, is not; no floor, no warning
    assert summaries == [["circle"], [], []]


@needs_node
def test_a_typed_share_to_keep_is_a_whole_number_from_5_to_90():
    expression = "['5', ' 90 ', '20', '4', '91', '12.5', '1e1', '', 'abc', '-10'].map(parseShare)"
    shares = node_json(("components", "reserve-dialog.js"), "parseShare", expression)
    assert shares == [5, 90, 20, None, None, None, None, None, None, None]
    dialog = read_static("js", "components", "reserve-dialog.js")
    assert "const SHARES = [10, 20, 30, 40, 50];" in dialog
    assert 'value: OTHER, text: t("ui.reference.reserve.other")' in dialog
    assert 't("ui.reference.reserve.typed_invalid", form.range)' in dialog and "if (body === null)" in dialog
    for language in ("en", "pt"):
        texts = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text("utf-8"))
        assert (
            "{min}" in texts["ui.reference.reserve.typed_invalid"]
            and "{max}" in texts["ui.reference.reserve.typed"]
        )
