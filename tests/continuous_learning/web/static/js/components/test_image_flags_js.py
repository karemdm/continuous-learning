from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node, node_json


@needs_node
def test_mark_query_sends_the_flag_and_the_check_only_when_they_narrow_the_list():
    # the chips Flagged / Checked / Not checked of Data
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


@needs_node
def test_the_counts_of_the_marks_ask_for_the_classes_on_screen_only_when_there_are_some():
    urls = dom_run(
        ("components", "image-flags.js"),
        """
        const urls = [];
        globalThis.fetch = async (url) => {
          urls.push(String(url));
          return { ok: true, status: 200, json: async () => ({}), headers: new Headers() };
        };
        await mod.readMarks("p1", "detection");
        await mod.readMarks("p1", "detection", ["c001", "c 2"]);
        await mod.readMarks("p1", "detection", [], { task: "2", job: "1" });
        return urls;
        """,
    )
    assert urls == [
        "/api/projects/p1/types/detection/marks",
        "/api/projects/p1/types/detection/marks?class_id=c001&class_id=c%202",
        "/api/projects/p1/types/detection/marks?task=2&job=1",
    ]
