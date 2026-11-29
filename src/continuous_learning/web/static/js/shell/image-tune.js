/**
 * The view-only adjustments of the Label image (brightness, contrast, gamma), kept per project in the browser.
 *
 * Industrial photos are often grey and flat; these three values make a defect easier to see on screen. They
 * change how the image is drawn and nothing else: the file, the thumbnails, the labels and the exports are
 * untouched.
 * @module shell/image-tune
 */

import { readSetting, writeSetting } from "./store.js";

/** The image as it is. */
export const ORIGINAL = Object.freeze({ brightness: 100, contrast: 100, gamma: 1 });

/** Range and step of each value (brightness and contrast in percent, gamma as a factor). */
export const LIMITS = Object.freeze({
  brightness: { min: 40, max: 250, step: 5 },
  contrast: { min: 40, max: 400, step: 5 },
  gamma: { min: 0.4, max: 3, step: 0.05 },
});

/**
 * Tell whether the values leave the image as it is.
 * @param {{brightness: number, contrast: number, gamma: number}} tune - the values.
 * @returns {boolean} true when all three are the original ones.
 */
export function isOriginal(tune) {
  return tune.brightness === ORIGINAL.brightness && tune.contrast === ORIGINAL.contrast && tune.gamma === ORIGINAL.gamma;
}

/**
 * Keep one value inside its range, and the original one when it is not a number.
 * @param {"brightness"|"contrast"|"gamma"} name - the value.
 * @param {unknown} value - what was read or typed.
 * @returns {number} the value inside the range.
 */
function clamp(name, value) {
  const { min, max } = LIMITS[name];
  const number = Number(value);
  return Number.isFinite(number) ? Math.min(max, Math.max(min, number)) : ORIGINAL[name];
}

/**
 * Read the values saved for a project.
 * @param {string} projectId - the project.
 * @returns {{brightness: number, contrast: number, gamma: number}} the values (the original ones when none saved
 *   or the saved text is not usable).
 */
export function readTune(projectId) {
  try {
    const saved = JSON.parse(readSetting(`image_tune_${projectId}`, "{}") ?? "{}");
    return { brightness: clamp("brightness", saved.brightness), contrast: clamp("contrast", saved.contrast), gamma: clamp("gamma", saved.gamma) };
  } catch (error) {
    return { ...ORIGINAL };
  }
}

/**
 * Save the values of a project (the original ones remove the entry).
 * @param {string} projectId - the project.
 * @param {{brightness: number, contrast: number, gamma: number}} tune - the values.
 */
export function writeTune(projectId, tune) {
  writeSetting(`image_tune_${projectId}`, isOriginal(tune) ? "{}" : JSON.stringify(tune));
}
