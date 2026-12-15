/**
 * The elements of the brush: the ring, the leader line and the option strip.
 * @module components/shapes/brush-dom
 */

import { el, svg } from "../../shell/dom.js";
import { writeSetting } from "../../shell/store.js";
import { FINGER_KEY, SMOOTH_KEY } from "./brush-config.js";
import { paintOptions, screenPerPixel, setSize, setTool } from "./brush-ring.js";
import { fillHolesOfTarget } from "./brush-stroke.js";
import { PRESETS, presetSize, SIZE_MAX, SIZE_MIN, sizeOfSlider, SLIDER_STEPS, SMOOTH_MAX } from "./mask-pixels.js";

/**
 * Build the ring, the leader line, the string of a smoothed stroke and the option strip (the tool buttons, the size, the presets, the smoothing and the
 * rest of the options).
 * @param {Object} s - the state of the brush.
 */
export function buildBrushDom(s) {
  s.ring = el("span", { class: "brush-ring", hidden: true, "aria-hidden": "true" });
  s.leader = el("span", { class: "brush-leader", hidden: true, "aria-hidden": "true" });
  // while a smoothed stroke trails the pointer, a line joins the ring (where the brush paints) to the pointer
  s.stringLine = svg("line", { class: "brush-string-line", "vector-effect": "non-scaling-stroke" });
  s.string = svg("svg", { class: "brush-string", viewBox: "0 0 1 1", preserveAspectRatio: "none", "aria-hidden": "true" });
  s.string.append(s.stringLine);
  s.string.style.display = "none";
  s.surface.append(s.string, s.leader, s.ring);
  s.brushButton = el("button", { type: "button", class: "segmented-btn brush-mode", "data-tool": "brush", "aria-pressed": "true" });
  s.eraserButton = el("button", { type: "button", class: "segmented-btn brush-mode", "data-tool": "eraser", "aria-pressed": "false" });
  s.modes = el("div", { class: "segmented brush-modes", role: "group" }, s.brushButton, s.eraserButton);
  s.sizeSlider = el("input", { type: "range", class: "brush-size-slider", min: "0", max: String(SLIDER_STEPS), step: "1" });
  s.sizeField = el("input", { type: "number", class: "input input-sm brush-size-field", min: String(SIZE_MIN), max: String(SIZE_MAX), step: "1", inputmode: "numeric" });
  s.sizeUnit = el("span", { class: "brush-unit", text: "px" });
  s.sizeLabel = el("label", { class: "brush-field" }, el("span", { class: "brush-field-name" }), s.sizeSlider);
  s.presets = el("div", { class: "segmented brush-presets", role: "group" }, ...Object.keys(PRESETS).map((name) => el("button", { type: "button", class: "segmented-btn brush-preset", "data-preset": name, text: name })));
  s.smoothSlider = el("input", { type: "range", class: "brush-smooth-slider", min: "0", max: String(SMOOTH_MAX), step: "1" });
  s.smoothValue = el("span", { class: "brush-smooth-value" });
  s.smoothLabel = el("label", { class: "brush-field" }, el("span", { class: "brush-field-name" }), s.smoothSlider, s.smoothValue);
  s.fingerBox = el("input", { type: "checkbox", class: "brush-finger" });
  s.fingerLabel = el("label", { class: "poly-option brush-finger-option" }, s.fingerBox, el("span"));
  s.holesButton = el("button", { type: "button", class: "btn btn-secondary btn-sm brush-holes" });
  s.reduced = el("span", { class: "brush-reduced", hidden: true });
  s.options = el("div", { class: "brush-options", hidden: true }, s.modes, s.sizeLabel, s.sizeField, s.sizeUnit, s.presets, s.smoothLabel, s.fingerLabel, s.holesButton, s.reduced);
}

/**
 * Wire the controls of the option strip.
 * @param {Object} s - the state of the brush.
 */
export function wireBrushOptions(s) {
  s.brushButton.addEventListener("click", () => setTool(s, "brush"));
  s.eraserButton.addEventListener("click", () => setTool(s, "eraser"));
  s.sizeSlider.addEventListener("input", () => setSize(s, sizeOfSlider(Number(s.sizeSlider.value)), false));
  s.sizeField.addEventListener("change", () => setSize(s, Number(s.sizeField.value) || s.size, false));
  s.presets.addEventListener("click", (event) => {
    const button = event.target.closest(".brush-preset");
    if (button) {
      setSize(s, presetSize(button.dataset.preset, screenPerPixel(s)), false);
    }
  });
  s.smoothSlider.addEventListener("input", () => {
    s.smooth = Number(s.smoothSlider.value);
    writeSetting(SMOOTH_KEY, String(s.smooth));
    paintOptions(s);
  });
  s.fingerBox.addEventListener("change", () => {
    s.underFinger = s.fingerBox.checked;
    writeSetting(FINGER_KEY, s.underFinger ? "on" : "off");
  });
  s.holesButton.addEventListener("click", () => fillHolesOfTarget(s));
}
