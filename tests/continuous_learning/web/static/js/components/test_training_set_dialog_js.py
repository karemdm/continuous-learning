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
        return [none, warning.className, [...warning.querySelectorAll("p")].map((p) => p.textContent)];
        """,
    )
    assert shown == [None, "trainset-warning", ["ui.trainset.few.title", "ui.trainset.few.empty"]]


def test_the_warning_of_an_empty_part_names_its_classes():
    # the text files: no runtime equivalent in Node
    for language in ("pt", "en"):
        path = STATIC_DIR.parents[1] / "i18n" / f"{language}.json"
        words = json.loads(path.read_text(encoding="utf-8"))
        assert "{classes}" in words["ui.trainset.few.empty"]
