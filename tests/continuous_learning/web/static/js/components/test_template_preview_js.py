from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "template-preview.js")


@needs_node
def test_each_type_lists_only_its_own_classes_with_their_names():
    code = """
    const box = mod.templatePreview({
      types: ["classification", "detection"],
      classes: [
        { name: "cat", color: "#ff0000", type: "classification" },
        { name: "dog", color: "#00ff00", type: "classification" },
        { name: "car", color: "#0000ff", type: "detection" },
      ],
    });
    return box.querySelectorAll(".template-type").map((section) => [
      section.querySelector(".template-type-title").textContent,
      section.querySelectorAll(".class-chip-name").map((name) => name.textContent),
    ]);
    """
    assert dom_run(MODULE, code) == [
        ["ui.type.classification.chip", ["cat", "dog"]],
        ["ui.type.detection.chip", ["car"]],
    ]


@needs_node
def test_a_type_without_classes_says_so_and_a_description_shows_first():
    code = """
    const box = mod.templatePreview({ types: ["anomaly"], classes: [], description: "A kit" });
    return [box.children[0].textContent, box.querySelector(".template-type .muted").textContent,
            box.querySelectorAll(".class-chip").length];
    """
    assert dom_run(MODULE, code) == ["A kit", "ui.template.no_classes", 0]


@needs_node
def test_without_a_description_no_description_line_is_drawn():
    code = """
    const box = mod.templatePreview({ types: ["classification"], classes: [], description: "" });
    return box.children.length;
    """
    assert dom_run(MODULE, code) == 1
