/**
 * The numbers, keys and texts of the brush.
 * @module components/shapes/brush-config
 */

import { readSetting } from "../../shell/store.js";

/** While a pen was seen this recently, a finger does not paint (a palm resting on the screen). */
export const PEN_MS = 1500;

/** The ring sits this far from a finger (`--brush-offset-touch`). */
export const OFFSET_PX = 56;

/** A reduced working grid below this scale shows the quiet strip "Painting at reduced detail". */
export const REDUCED_SCALE = 0.5;

/** The names of the presets, for their tooltips. */
export const PRESET_TEXTS = { S: "ui.brush.preset.small", M: "ui.brush.preset.medium", L: "ui.brush.preset.large" };

export const SIZE_KEY = "brush_size";

export const SMOOTH_KEY = "brush_smooth";

export const FINGER_KEY = "brush_under_finger";

/**
 * Read a number setting within limits.
 * @param {string} key - the setting.
 * @param {number} fallback - the value when it is not set.
 * @param {number} low - the lowest value.
 * @param {number} high - the highest value.
 * @returns {number} the value.
 */
export function readNumber(key, fallback, low, high) {
  const value = Number(readSetting(key, String(fallback)));
  return Number.isFinite(value) ? Math.min(high, Math.max(low, Math.round(value))) : fallback;
}
