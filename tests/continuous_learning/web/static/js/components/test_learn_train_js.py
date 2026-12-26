from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "learn-train.js")


@needs_node
def test_the_label_key_depends_on_whether_the_type_learns_in_train_with_shapes():
    shown = dom_run(
        MODULE,
        'return ["segmentation", "classification", "anomaly"].map((type) => mod.trainKey(type));',
    )
    assert shown == ["ui.learn.to_train_shapes", "ui.learn.to_train", "ui.learn.to_train"]


@needs_node
def test_opening_train_goes_to_the_train_tab_of_the_models_page():
    shown = dom_run(
        MODULE,
        """
        globalThis.location = { hash: "" };
        mod.openTrain("p7");
        return window.location.hash;
        """,
    )
    assert shown == "#/p/p7/models/train"
