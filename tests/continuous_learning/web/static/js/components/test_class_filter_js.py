# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node, node_json, read_static


@needs_node
def test_a_class_name_is_cut_at_eighteen_characters_and_an_empty_list_names_its_classes():
    expression = """(() => ({
  cut: [shortName("Hail"), shortName("a".repeat(18)), shortName("b".repeat(19))],
}))()"""
    result = node_json(("components", "class-filter.js"), "shortName", expression)
    assert result["cut"] == ["Hail", "a" * 18, "b" * 18 + "…"]
    empty = read_static("js", "components", "review", "review-empty.js")
    assert "classNames.length > 0" in empty and "ui.filter.show_all_classes" in empty
    bar = read_static("js", "components", "filter-bar.js")
    assert "createClassFilter" in bar and "chip-class" not in bar


@needs_node
def test_one_class_chip_is_cleared_by_its_own_x_and_clear_comes_from_two_classes_on():
    shown = dom_run(
        ("components", "class-filter.js"),
        """
        globalThis.matchMedia = () => ({ matches: false, addEventListener() {} });
        const classes = [{ id: "c1", name: "Cat", color: "#123456" }, { id: "c2", name: "Dog", color: "#654321" }];
        const filter = mod.createClassFilter({ projectId: "p1", type: "classification", classes, onChange() {} });
        filter.set(["c1"]);
        const one = [filter.element.querySelectorAll(".class-chip-remove").length, filter.element.querySelector(".class-clear") !== null];
        filter.set(["c1", "c2"]);
        return { one, two: filter.element.querySelector(".class-clear") !== null };
        """,
    )
    assert shown == {"one": [1, False], "two": True}


@needs_node
def test_the_add_button_shows_only_when_the_type_has_classes():
    shown = dom_run(
        ("components", "class-filter.js"),
        """
        globalThis.matchMedia = () => ({ matches: false, addEventListener() {} });
        const filter = mod.createClassFilter({ projectId: "p1", type: "classification", classes: [], onChange() {} });
        const add = filter.element.querySelector("[data-class-add]");
        const none = add.hidden;
        filter.setClasses([{ id: "c1", name: "Cat", color: "#123456" }]);
        return { none, some: add.hidden };
        """,
    )
    assert shown == {"none": True, "some": False}


@needs_node
def test_the_add_button_is_a_chip_with_a_small_icon_like_the_tags_chip_beside_it():
    shown = dom_run(
        ("components", "class-filter.js"),
        """
        globalThis.matchMedia = () => ({ matches: false, addEventListener() {} });
        const filter = mod.createClassFilter({ projectId: "p1", type: "classification", classes: [{ id: "c1", name: "Cat", color: "#123456" }], onChange() {} });
        const add = filter.element.querySelector("[data-class-add]");
        return [add.className, add.querySelector("svg.icon") !== null, add.textContent];
        """,
    )
    assert shown == ["chip class-add", True, "ui.filter.add_class"]
    css = read_static("css", "tags.css")
    assert ".tag-filter-button .icon, .class-filter .class-add .icon {" in css
    assert ".label-queue .class-filter { flex: 0 1 auto; }" in read_static("css", "label.css")
