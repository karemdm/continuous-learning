# ruff: noqa: E501 (lines of JavaScript)
import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import (
    STATIC_DIR,
    needs_node,
    node_json,
    read_labeled_dialog,
    read_static,
)

from continuous_learning.core.errors import texts

MODULE = ("components", "labeled-mapping.js")
PURPOSE_URL = json.dumps(STATIC_DIR.joinpath("js", "components", "labeled-purpose.js").as_uri())
I18N_URL = json.dumps(STATIC_DIR.joinpath("js", "shell", "i18n.js").as_uri())
EN_TEXTS = json.dumps(str(STATIC_DIR.parents[1] / "i18n" / "en.json"))


@needs_node
def test_a_name_with_no_class_picked_is_not_counted_as_labelled():
    expression = (
        "summarize([{name: 'a', images: 3}, {name: 'b', images: 2}], new Map(["
        "['a', {action: 'existing', classId: null, newName: 'a'}], "
        "['b', {action: 'existing', classId: 'c1', newName: 'b'}]]), [{id: 'c1', name: 'Normal'}])"
    )
    total = node_json(("components", "labeled-mapping.js"), "summarize", expression)
    assert (total["labelled"], total["unassigned"], total["ignored"]) == (2, 3, 0)


@needs_node
def test_an_image_with_several_names_counts_once_in_the_summary():
    expression = (
        "summarize([{name: 'a', images: 3}, {name: 'b', images: 1}, {name: 'c', images: 2}], new Map(["
        "['a', {action: 'new', classId: null, newName: 'a'}], "
        "['b', {action: 'new', classId: null, newName: 'b'}], "
        "['c', {action: 'ignore', classId: null, newName: 'c'}]]), [], 'images', "
        "[{names: ['a', 'b'], images: 1}, {names: ['a'], images: 2}, {names: ['c'], images: 2}])"
    )
    total = node_json(("components", "labeled-mapping.js"), "summarize", expression)
    assert (total["images"], total["labelled"], total["ignored"]) == (5, 3, 2)
    assert total["created"] == ["a", "b"]


def test_a_name_with_no_class_picked_blocks_the_import():
    # the refusal belongs to the preview dialog, which needs a whole preview of a folder to draw
    dialog = read_labeled_dialog()
    assert "sum.unassigned > 0" in dialog and 'return t("ui.labeled.unassigned")' in dialog


@needs_node
def test_the_split_line_of_an_import_counts_the_images_the_apply_draws_and_agrees_in_number():
    """Boxes and shapes split from the sets of classes, as the apply does; 1 image is singular."""
    shown = dom_run(
        MODULE,
        f"""
        globalThis.fetch = async () => {{
          const {{ readFileSync }} = await import("node:fs");
          const words = JSON.parse(readFileSync({EN_TEXTS}, "utf-8"));
          return {{ ok: true, status: 200, json: async () => words, headers: new Headers() }};
        }};
        await (await import({I18N_URL})).setLanguage("en", false);
        const purposes = await import({PURPOSE_URL});
        """
        + """
        const table = mod.createMappingTable({ classes: [{ id: "c1", name: "cat" }], onChange() {} });
        table.setGroups([{ name: "cat", images: 3, suggestion: { action: "existing", class_id: "c1" } }, { name: "dog", images: 1, suggestion: { action: "new", name: "dog" } }]);
        const line = (sets) => {
          const split = table.classSets(sets);
          const purpose = purposes.createPurposeChooser({ onChange() {} });
          purpose.element.querySelector("#labeled-purpose-measure_all").dispatchEvent(new Event("change"));
          purpose.paint(split.totals, Infinity, null, split.sets);
          return [split, purpose.element.querySelector(".purpose-total").textContent];
        };
        const [split, many] = line([{ names: ["cat"], images: 2 }, { names: ["cat", "dog"], images: 1 }]);
        const [, one] = line([{ names: ["cat", "dog"], images: 1 }]);
        return { split, many, one };
        """,
    )
    # an image with a cat and a dog is one image of each class, and one image of the import
    assert shown["split"]["sets"] == [
        {"keys": ["id:c1"], "images": 2},
        {"keys": ["id:c1", "new:dog"], "images": 1},
    ]
    assert [item["images"] for item in shown["split"]["totals"]] == [3, 1]
    assert shown["many"] == "0 images teach, 3 are kept to measure."
    assert shown["one"] == "0 images teach, 1 is kept to measure."
    preview = read_static("js", "components", "boxes", "boxes-dialog-preview.js")
    assert (
        "s.purpose.paint(split.totals, Infinity, null, split.sets);" in preview
    )  # boxes and shapes split the same way
    for lang in ("en", "pt"):
        words = texts(lang)
        assert words["ui.labeled.purpose.keep_count.one"] != words["ui.labeled.purpose.keep_count.other"]
        assert words["ui.labeled.purpose.teach_count.one"] != words["ui.labeled.purpose.teach_count.other"]
