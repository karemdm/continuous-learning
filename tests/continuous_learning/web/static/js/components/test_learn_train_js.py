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
def test_opening_train_remembers_the_tab_of_the_project_and_goes_to_its_models_page():
    shown = dom_run(
        MODULE,
        """
        globalThis.location = { hash: "" };
        mod.openTrain("p7");
        return { tab: localStorage.getItem("cl.models_tab_p7"), hash: window.location.hash };
        """,
    )
    assert shown == {"tab": "train", "hash": "#/p/p7/models"}
