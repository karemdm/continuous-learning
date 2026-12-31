# ruff: noqa: E501 (lines of JavaScript)
import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

from continuous_learning.web.pages import STATIC_DIR


@needs_node
def test_the_training_set_dialog_warns_of_the_classes_a_part_holds_none_of():
    shown = dom_run(
        ("components", "training-set-dialog.js"),
        """
        const classes = [{ id: "c1", name: "cat" }, { id: "c2", name: "dog" }];
        const none = mod.fewWarning({ few: [], empty: [], classes, minimum: 3 });
        const warning = mod.fewWarning({ few: [], empty: [{ class: "c2", part: "test" }, { class: "c2", part: "val" }], classes, minimum: 3 });
        return [none, warning.className, [...warning.querySelectorAll("summary, p")].map((p) => p.textContent)];
        """,
    )
    assert shown == [None, "trainset-warning", ["ui.trainset.few.title", "ui.trainset.few.empty"]]


@needs_node
def test_the_images_with_no_class_are_none_of_these_in_classification_and_no_object_elsewhere():
    shown = dom_run(
        ("components", "training-set-dialog.js"),
        """
        const part = (none) => ({ images: 2, classes: { c1: 1 }, no_object: none });
        const preview = { few: [], shares: { train: 70, val: 15, test: 15 }, actual: { train: 70, val: 15, test: 15 }, classes: [{ id: "c1", name: "cat" }],
          parts: { train: part(1), val: part(0), test: part(0) } };
        const rows = (type) => [...mod.previewTable(preview, type).querySelectorAll("tbody th")].map((th) => th.textContent);
        return [rows("classification"), rows("detection")];
        """,
    )
    assert shown == [
        ["cat", "ui.label.none_of_these", "ui.trainset.preview.images"],
        ["cat", "ui.trainset.preview.no_object", "ui.trainset.preview.images"],
    ]


@needs_node
def test_the_preview_headers_show_the_real_shares_and_a_note_says_when_they_differ():
    shown = dom_run(
        ("components", "training-set-dialog.js"),
        """
        const part = { images: 2, classes: {}, no_object: 0 };
        const preview = { few: [], shares: { train: 70, val: 15, test: 15 }, actual: { train: 55, val: 23, test: 22 }, differs: true,
          classes: [], parts: { train: part, val: part, test: part } };
        const heads = [...mod.previewTable(preview).querySelectorAll("thead th")].map((th) => th.textContent);
        return [heads, mod.differsNote({ ...preview, differs: false }), mod.differsNote(preview).textContent];
        """,
    )
    assert shown == [
        [
            "ui.trainset.preview.class",
            "ui.trainset.part.train · 55%",
            "ui.trainset.part.val · 23%",
            "ui.trainset.part.test · 22%",
        ],
        None,
        "ui.trainset.preview.differs",
    ]


def test_the_warning_of_an_empty_part_names_its_classes():
    # the text files: no runtime equivalent in Node
    for language in ("pt", "en"):
        path = STATIC_DIR.parents[1] / "i18n" / f"{language}.json"
        words = json.loads(path.read_text(encoding="utf-8"))
        assert "{classes}" in words["ui.trainset.few.empty"]
