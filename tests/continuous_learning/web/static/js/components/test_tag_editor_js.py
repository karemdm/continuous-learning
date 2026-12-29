from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node, node_json


@needs_node
def test_count_tags_counts_each_tag_once_per_image_whatever_its_case():
    expression = 'countTags([{tags: ["Night", "b"]}, {tags: ["night"]}, {}])'
    assert node_json(("components", "tag-editor.js"), "countTags", expression) == [
        {"name": "b", "count": 1},
        {"name": "Night", "count": 2},
    ]


@needs_node
def test_the_tags_of_the_project_are_read_when_the_box_takes_the_focus_not_for_each_image():
    shown = dom_run(
        ("components", "tag-editor.js"),
        """
        const asked = [];
        globalThis.fetch = async (url) => {
          asked.push(String(url));
          const json = async () => ({ tags: [{ name: "night" }] });
          return { ok: true, status: 200, headers: new Headers(), json };
        };
        const editor = mod.createTagEditor({ projectId: "p1", onChange() {} });
        editor.show([{ id: "i1" }]);
        editor.show([{ id: "i2" }]);
        for (let i = 0; i < 5; i += 1) await tick();
        const shown = asked.length;
        editor.element.querySelector(".tag-input").dispatchEvent(new Event("focus"));
        for (let i = 0; i < 5; i += 1) await tick();
        return [shown, asked, editor.element.querySelector("datalist").children.length];
        """,
    )
    assert shown == [0, ["/api/projects/p1/tags"], 1]
