/**
 * The elements of the brush: the ring, the leader line and the option strip.
 * @module components/shapes/brush-dom
 */

import { el, svg } from "../../shell/dom.js";
import { writeSetting } from "../../shell/store.js";
import { FINGER_KEY, SMOOTH_KEY } from "./brush-config.js";
import { paintOptions, setSize } from "./brush-ring.js";
import { fillHolesOfTarget } from "./brush-stroke.js";
import { sizeOfSlider, SLIDER_STEPS, SMOOTH_MAX } from "./mask-pixels.js";

/**
 * Build the ring, the leader line, the string of a smoothed stroke and the option strip: one size slider
 * with its value, the smoothing and the rest of the options (the left toolbar picks the brush or the eraser).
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
  s.sizeSlider = el("input", { type: "range", class: "brush-size-slider", min: "0", max: String(SLIDER_STEPS), step: "1" });
  s.sizeValue = el("span", { class: "brush-size-value" });
  s.sizeLabel = el("label", { class: "brush-field" }, el("span", { class: "brush-field-name" }));
  s.sizeLabel.append(s.sizeSlider, s.sizeValue);
  s.smoothSlider = el("input", { type: "range", class: "brush-smooth-slider", min: "0", max: String(SMOOTH_MAX), step: "1" });
  s.smoothValue = el("span", { class: "brush-smooth-value" });
  s.smoothLabel = el("label", { class: "brush-field" }, el("span", { class: "brush-field-name" }), s.smoothSlider, s.smoothValue);
  s.fingerBox = el("input", { type: "checkbox", class: "brush-finger" });
  s.fingerLabel = el("label", { class: "poly-option brush-finger-option" }, s.fingerBox, el("span"));
  s.holesButton = el("button", { type: "button", class: "btn btn-secondary btn-sm brush-holes" });
  s.reduced = el("span", { class: "brush-reduced", hidden: true });
  s.options = el("div", { class: "brush-options", role: "group", hidden: true }, s.sizeLabel, s.smoothLabel, s.fingerLabel);
  s.options.append(s.holesButton, s.reduced);
}

/**
 * Wire the controls of the option strip.
 * @param {Object} s - the state of the brush.
 */
export function wireBrushOptions(s) {
  s.sizeSlider.addEventListener("input", () => setSize(s, sizeOfSlider(Number(s.sizeSlider.value)), false));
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
