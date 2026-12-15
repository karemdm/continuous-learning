from tests.continuous_learning.web.page_helpers import needs_node, node_json


@needs_node
def test_the_label_queue_filters_by_tags_and_a_tag_change_reaches_its_images():
    # issue #1315: the Label queue filters by tags with the state and the class, and the Info tab edits them
    expression = """await (async () => {
        const images = [{id: "a", tags: ["night"]}, {id: "b"}];
        const scopes = [];
        let counted = 0;
        const shown = [];
        const s = {queueScope: {type: "detection", task: "t1"},
            queue: {setScope: async (...args) => scopes.push(args), itemAt: (index) => images[index]},
            tagFilter: {reload: () => { counted += 1; }, set: (chosen) => shown.push(chosen)}};
        await filterByTags(s, s.queueScope, {names: ["night", "dim"], mode: "all"});
        onTagChange(s, {kind: "rename", name: "Night", to: "noite"});
        onTagChange(s, {kind: "add", ids: ["b"], name: "lote 1"});
        return [scopes, s.tags, shown, images.map((image) => image.tags ?? []), counted];
    })()"""
    # issue #1406: a chosen tag that is renamed stays chosen under its new name; the queue only takes the new
    # parameters (quiet), so it stays in place
    assert node_json(("components", "label-tags.js"), "filterByTags, onTagChange", expression) == [
        [
            [{"type": "detection", "task": "t1", "tag": ["night", "dim"], "tag_mode": "all"}],
            [{"type": "detection", "task": "t1", "tag": ["noite", "dim"], "tag_mode": "all"}, True],
        ],
        {"names": ["noite", "dim"], "mode": "all"},
        [{"names": ["noite", "dim"], "mode": "all"}],
        [["noite"], ["lote 1"]],
        2,
    ]
