/**
 * The ring, the option strip and the tool of the brush.
 * @module components/shapes/brush-ring
 */

import { formatNumber } from "../../shell/format.js";
import { t } from "../../shell/i18n.js";
import { writeSetting } from "../../shell/store.js";
import { PRESET_TEXTS, REDUCED_SCALE, SIZE_KEY } from "./brush-config.js";
import { finish } from "./brush-stroke.js";
import { clampSize, paintInto, RING_MIN_PX, SIZE_MAX, SIZE_MIN, sliderOfSize } from "./mask-pixels.js";

/** Screen pixels between the brush and the pointer from which the string of a smoothed stroke shows. */
const STRING_MIN_PX = 2;

/**
 * Tell how many screen pixels one pixel of the image is now.
 * @param {Object} s - the state of the editor.
 * @returns {number} the ratio.
 */
export function screenPerPixel(s) {
  return s.host.scale().width / s.host.image().width;
}

/**
 * Change the size of the brush, keep it and show it.
 * @param {Object} s - the state of the editor.
 * @param {number} next - the size asked for, pixels of the image.
 * @param {boolean} clamp - keep the ring between 4 and 400 screen pixels (keys and presets).
 */
export function setSize(s, next, clamp) {
  const kept = Math.min(SIZE_MAX, Math.max(SIZE_MIN, Math.round(next)));
  s.size = clamp ? clampSize(kept, screenPerPixel(s)) : kept;
  writeSetting(SIZE_KEY, String(s.size));
  paintOptions(s);
  placeRing(s);
  s.host.paintHud();
}

/**
 * Write the values of the option strip.
 * @param {Object} s - the state of the editor.
 */
export function paintOptions(s) {
  s.brushButton.setAttribute("aria-pressed", String(s.tool === "brush"));
  s.eraserButton.setAttribute("aria-pressed", String(s.tool === "eraser"));
  s.sizeSlider.value = String(sliderOfSize(s.size));
  if (document.activeElement !== s.sizeField) {
    s.sizeField.value = String(s.size);
  }
  s.smoothSlider.value = String(s.smooth);
  s.smoothValue.textContent = formatNumber(s.smooth);
  s.fingerBox.checked = s.underFinger;
  s.reduced.hidden = s.layer.grid().scale >= REDUCED_SCALE;
}

/**
 * Give the target of the brush: the selected mask.
 * @param {Object} s - the state of the editor.
 * @returns {Object|null} the mask, or null (a new one is made).
 */
export function brushTarget(s) {
  const chosen = s.host.selected();
  return chosen?.kind === "mask" ? chosen : null;
}

/**
 * Give where a smoothed stroke paints while it trails the pointer (Smooth strokes), or null when it is on it.
 * @param {Object} s - the state of the editor.
 * @returns {number[]|null} the relative point the brush paints at.
 */
export function trailingPoint(s) {
  if (s.stroke === null || !s.stroke.moved || s.smooth <= 0 || s.cursor === null) {
    return null;
  }
  const grid = s.layer.grid();
  const at = [s.stroke.smoothed[0] / grid.width, s.stroke.smoothed[1] / grid.height];
  const apart = Math.hypot(at[0] - s.cursor[0], at[1] - s.cursor[1]) * s.host.scale().width;
  return apart >= STRING_MIN_PX ? at : null;
}

/**
 * Draw the string from the point a smoothed stroke paints at to the pointer, or hide it.
 * @param {Object} s - the state of the editor.
 * @param {number[]|null} at - the trailing point (`trailingPoint`), or null.
 */
function placeString(s, at) {
  s.string.style.display = at === null ? "none" : "";
  if (at === null) {
    return;
  }
  for (const [name, value] of [["x1", at[0]], ["y1", at[1]], ["x2", s.cursor[0]], ["y2", s.cursor[1]]]) {
    s.stringLine.setAttribute(name, String(value));
  }
}

/**
 * Place the ring where the brush paints (behind the pointer while a smoothed stroke trails it, with the string
 * to the pointer) and the leader line of a finger.
 * @param {Object} s - the state of the editor.
 * @param {number[]|null} [finger] - the finger, relative, when the ring is offset from it.
 */
export function placeRing(s, finger = null) {
  const shown = s.showRing && s.cursor !== null && (s.tool === "brush" || s.tool === "eraser");
  s.ring.hidden = !shown;
  s.leader.hidden = !shown || finger === null;
  const trailing = shown && finger === null ? trailingPoint(s) : null;
  placeString(s, trailing);
  if (!shown) {
    return;
  }
  const at = trailing ?? s.cursor;
  const screen = s.size * screenPerPixel(s);
  const color = s.host.classOf(s.stroke?.classId ?? s.host.currentClass()?.id)?.color ?? "#808080";
  s.ring.style.left = `${at[0] * 100}%`;
  s.ring.style.top = `${at[1] * 100}%`;
  s.ring.style.width = `${(s.size / s.host.image().width) * 100}%`;
  s.ring.style.height = `${(s.size / s.host.image().height) * 100}%`;
  s.ring.style.setProperty("--c", color);
  s.ring.classList.toggle("is-eraser", s.stroke ? s.stroke.mode === "eraser" : s.tool === "eraser");
  s.ring.classList.toggle("is-tiny", screen < RING_MIN_PX);
  if (finger !== null) {
    s.leader.style.left = `${s.cursor[0] * 100}%`;
    s.leader.style.top = `${Math.min(s.cursor[1], finger[1]) * 100}%`;
    s.leader.style.height = `${Math.abs(s.cursor[1] - finger[1]) * 100}%`;
  }
}

/**
 * Turn a relative point into a point of the grid.
 * @param {Object} s - the state of the editor.
 * @param {number[]} point - relative `[x, y]`.
 * @returns {number[]} `[x, y]` on the grid.
 */
export function onGrid(s, point) {
  const grid = s.layer.grid();
  return [point[0] * grid.width, point[1] * grid.height];
}

/**
 * Give the values of a list of masks on the whole grid (1 where any is set).
 * @param {Object} s - the state of the editor.
 * @param {Object[]} masks - the masks.
 * @returns {Uint8Array} the values.
 */
export function valuesOfMasks(s, masks) {
  const grid = s.layer.grid();
  const values = new Uint8Array(grid.width * grid.height);
  const whole = { x: 0, y: 0, w: grid.width, h: grid.height };
  for (const mask of masks) {
    paintInto(s.host.pixels(mask), values, whole);
  }
  return values;
}

/**
 * Change the tool; a stroke in progress ends.
 * @param {Object} s - the state of the editor.
 * @param {string} next - the tool.
 */
export function setTool(s, next) {
  if (s.stroke !== null) {
    finish(s);
  }
  s.pen = false;
  s.tool = next;
  s.options.hidden = next !== "brush" && next !== "eraser";
  s.surface.dataset.tool = next;
  paintOptions(s);
  placeRing(s);
  s.host.paintHud();
}

/**
 * Write the texts of the option strip (again after a change of the language).
 * @param {Object} s - the state of the editor.
 */
export function refresh(s) {
  s.brushButton.textContent = t("ui.brush.tool.brush");
  s.eraserButton.textContent = t("ui.brush.tool.eraser");
  s.brushButton.title = t("ui.brush.tool.brush_hint");
  s.eraserButton.title = t("ui.brush.tool.eraser_hint");
  s.modes.setAttribute("aria-label", t("ui.brush.tool"));
  s.sizeLabel.querySelector(".brush-field-name").textContent = t("ui.brush.size");
  s.sizeSlider.setAttribute("aria-label", t("ui.brush.size"));
  s.sizeField.setAttribute("aria-label", t("ui.brush.size_px"));
  s.sizeField.title = t("ui.brush.size_hint");
  s.presets.setAttribute("aria-label", t("ui.brush.presets"));
  for (const button of s.presets.querySelectorAll(".brush-preset")) {
    button.title = t(PRESET_TEXTS[button.dataset.preset]);
  }
  s.smoothLabel.querySelector(".brush-field-name").textContent = t("ui.brush.smooth");
  s.smoothLabel.title = t("ui.brush.smooth_hint");
  s.smoothSlider.setAttribute("aria-label", t("ui.brush.smooth"));
  s.fingerLabel.querySelector("span").textContent = t("ui.brush.under_finger");
  s.holesButton.textContent = t("ui.brush.holes");
  s.holesButton.title = t("ui.brush.holes_hint");
  s.reduced.textContent = t("ui.brush.reduced");
  s.options.setAttribute("aria-label", t("ui.brush.options"));
  paintOptions(s);
}
