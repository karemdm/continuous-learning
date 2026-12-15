from tests.continuous_learning.web.page_helpers import COMPONENTS


def test_the_handles_are_labelled_sliders_with_a_spoken_value_and_keys():
    script = (COMPONENTS / "color-picker.js").read_text(encoding="utf-8")
    assert script.count('role: "slider"') == 2 and script.count("tabindex") == 2
    for key in ("ui.color.area", "ui.color.hue", "ui.color.area_value", "ui.color.hue_value"):
        assert f't("{key}"' in script
    assert "pointerdown" in script and "setPointerCapture" in script and "touch-action" not in script
