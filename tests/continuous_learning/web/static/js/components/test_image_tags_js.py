from tests.continuous_learning.web.page_helpers import needs_node, node_json


@needs_node
def test_a_tag_change_is_written_into_the_images_on_screen():
    expression = """(() => {
        const images = [{id: "a", tags: ["Night"]}, {id: "b"}, {id: "c", tags: ["dim", "night"]}];
        const added = applyTagChange(images, {kind: "add", ids: ["a", "b"], name: "Blurry"}).map((i) => i.id);
        const removed = applyTagChange(images, {kind: "remove", ids: ["a"], name: "NIGHT"}).map((i) => i.id);
        const renamed = applyTagChange(images, {kind: "rename", name: "night", to: "Dim"}).map((i) => i.id);
        return [added, removed, renamed, images.map((i) => i.tags), sameTag(" Bad  light ", "bad light")];
    })()"""
    assert node_json(("components", "image-tags.js"), "applyTagChange, sameTag", expression) == [
        ["a", "b"],
        ["a"],
        ["c"],
        [["Blurry"], ["Blurry"], ["Dim"]],
        True,
    ]
