# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node


@needs_node
def test_the_handles_are_labelled_sliders_with_a_spoken_value_keys_and_a_pointer_drag():
    shown = dom_run(
        ("components", "color-picker.js"),
        """
        const colors = [];
        const picker = mod.createColorPicker({ color: "#ff0000", onChange: (color) => colors.push(color) });
        const [area, hue] = picker.element.children;
        const sliders = [area, hue].map((node) => [node.getAttribute("role"), node.getAttribute("tabindex"), node.getAttribute("aria-label"), node.getAttribute("aria-valuetext")]);
        const key = (node, name) => node.dispatchEvent(Object.assign(new Event("keydown", { cancelable: true }), { key: name, shiftKey: false }));
        key(hue, "ArrowRight");
        const hueAfterKey = hue.getAttribute("aria-valuenow");
        const captured = [];
        area.setPointerCapture = (id) => captured.push(id);
        area.rect = { left: 0, top: 0, width: 200, height: 100 };
        area.dispatchEvent(Object.assign(new Event("pointerdown", { cancelable: true }), { button: 0, pointerId: 7, clientX: 100, clientY: 25 }));
        return { sliders, hueAfterKey, captured, area: area.getAttribute("aria-valuenow"), colors: colors.length,
          touch: [picker.element, area, hue].some((node) => node.style.touchAction !== undefined) };
        """,
    )
    assert shown["sliders"] == [
        ["slider", "0", "ui.color.area", "ui.color.area_value"],
        ["slider", "0", "ui.color.hue", "ui.color.hue_value"],
    ]
    assert shown["hueAfterKey"] != "0" and shown["captured"] == [7] and shown["area"] == "50"
    assert shown["colors"] == 2 and shown["touch"] is False
