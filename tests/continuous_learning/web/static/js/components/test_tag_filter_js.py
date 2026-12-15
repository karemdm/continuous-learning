from tests.continuous_learning.web.page_helpers import needs_node, node_json, read_static


@needs_node
def test_tag_query_sends_each_tag_and_the_mode_only_with_several():
    expression = """[tagQuery(NO_TAGS), tagQuery({names: ["Night"], mode: "all"}),
        tagQuery({names: ["Night", "blurry"], mode: "all"})]"""
    assert node_json(("components", "tag-filter.js"), "tagQuery, NO_TAGS", expression) == [
        {},
        {"tag": ["Night"]},
        {"tag": ["Night", "blurry"], "tag_mode": "all"},
    ]


@needs_node
def test_a_renamed_tag_stays_chosen_in_the_tag_filter_under_its_new_name():
    # issue #1406: the filter follows the new name (a rename onto a tag already chosen counts once)
    expression = """(() => {
        const chosen = {names: ["Night", "dim"], mode: "all"};
        return [
            renameChosen(chosen, {kind: "rename", name: "night", to: "noite"}),
            renameChosen(chosen, {kind: "rename", name: "night", to: "Dim"}),
            renameChosen(chosen, {kind: "rename", name: "blurry", to: "soft"}) === chosen,
            renameChosen(chosen, {kind: "remove", ids: ["a"], name: "night"}) === chosen,
        ];
    })()"""
    assert node_json(("components", "tag-filter.js"), "renameChosen", expression) == [
        {"names": ["noite", "dim"], "mode": "all"},
        {"names": ["Dim"], "mode": "all"},
        True,
        True,
    ]
    tags = read_static("js", "components", "data", "data-tags.js").replace("\r\n", "\n")
    assert "const renamed = renameChosen(s.tags, change);" in tags
    assert "s.tags = renamed;\n    s.tagFilter?.set(renamed);" in tags
    queue = read_static("js", "components", "label-queue.js")
    assert "return quiet ? Promise.resolve(!s.failed) : reload(s, s.filter, null);" in queue
