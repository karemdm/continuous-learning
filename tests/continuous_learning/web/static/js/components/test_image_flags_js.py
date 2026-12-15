from tests.continuous_learning.web.page_helpers import needs_node, node_json


@needs_node
def test_mark_query_sends_the_flag_and_the_check_only_when_they_narrow_the_list():
    # issue #1316: the chips Flagged / Checked / Not checked of Data
    expression = """[markQuery(NO_MARKS), markQuery({flagged: true, checked: null}),
        markQuery({flagged: false, checked: false}), markQuery({flagged: true, checked: true}),
        marksChosen(NO_MARKS), marksChosen({flagged: false, checked: false})]"""
    assert node_json(("components", "image-flags.js"), "markQuery, marksChosen, NO_MARKS", expression) == [
        {},
        {"flagged": "true"},
        {"checked": "false"},
        {"flagged": "true", "checked": "true"},
        False,
        True,
    ]


@needs_node
def test_a_flag_change_is_written_into_the_images_on_screen_and_keeps_the_time_of_the_flag():
    expression = """(() => {
        const images = [{id: "a", flag: {note: "", at: "t0"}}, {id: "b", flag: null}, {id: "c"}];
        const change = {kind: "add", ids: ["a", "b"], note: "blurry", at: "t1"};
        const added = applyFlagChange(images, change).map((i) => i.id);
        const removed = applyFlagChange(images, {kind: "remove", ids: ["b", "c"]}).map((i) => i.id);
        return [added, removed, images.map((i) => i.flag ?? null)];
    })()"""
    assert node_json(("components", "image-flags.js"), "applyFlagChange", expression) == [
        ["a", "b"],
        ["b"],
        [{"note": "blurry", "at": "t0"}, None, None],
    ]
