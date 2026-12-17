# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("shell", "image-tune.js")


@needs_node
def test_the_image_adjustments_are_kept_per_project_and_can_go_back_to_the_original():
    shown = dom_run(
        MODULE,
        """
        const fresh = mod.readTune("p1");
        mod.writeTune("p1", { brightness: 150, contrast: 120, gamma: 1.5 });
        const kept = mod.readTune("p1");
        const other = mod.readTune("p2");
        mod.writeTune("p1", { ...mod.ORIGINAL });
        return { fresh, kept, other, back: mod.readTune("p1"), stored: localStorage.getItem("cl.image_tune_p1") };
        """,
    )
    assert shown["fresh"] == {"brightness": 100, "contrast": 100, "gamma": 1}
    assert shown["kept"] == {"brightness": 150, "contrast": 120, "gamma": 1.5}
    assert shown["other"] == shown["fresh"] and shown["back"] == shown["fresh"]


@needs_node
def test_a_saved_value_outside_its_range_or_not_a_number_is_corrected():
    shown = dom_run(
        MODULE,
        """
        localStorage.setItem("cl.image_tune_p1", JSON.stringify({ brightness: 9999, contrast: "x", gamma: 0 }));
        const clamped = mod.readTune("p1");
        localStorage.setItem("cl.image_tune_p1", "not json");
        return { clamped, broken: mod.readTune("p1"), original: mod.isOriginal(mod.ORIGINAL) };
        """,
    )
    assert shown["clamped"] == {"brightness": 250, "contrast": 100, "gamma": 0.4}
    assert shown["broken"] == {"brightness": 100, "contrast": 100, "gamma": 1}
    assert shown["original"] is True
