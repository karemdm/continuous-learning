/**
 * How long a training may take, from the trainings this project already ran: never a fixed number.
 *
 * A finished run of the same family, variant and kind of device gives its seconds per image and epoch (from its
 * start to its end, over the images it learned from times the epochs it ran). The median of the newest ones, times
 * the images and the epochs of the next run, is an upper bound: the early stop may end it sooner.
 * @module shell/train-estimate
 */

import { deviceKind } from "./families.js";

/** The newest finished runs an estimate is made from. */
export const ESTIMATE_RUNS = 5;

/**
 * Give the seconds per image and epoch of a finished run, or null when it cannot be read.
 * @param {Object} run - a row of the run feed (`started`, `finished`, `epochs`, `support`).
 * @returns {number|null} the rate.
 */
export function runRate(run) {
  const seconds = (Date.parse(run.finished) - Date.parse(run.started)) / 1000;
  const images = Number(run.support?.images ?? 0);
  const epochs = Number(run.epochs ?? 0);
  if (!Number.isFinite(seconds) || seconds <= 0 || images <= 0 || epochs <= 0) {
    return null;
  }
  return seconds / (images * epochs);
}

/**
 * Find the rate of the newest finished runs like the next one: same family, variant and kind of device.
 * @param {Array<Object>} runs - the run feed, newest first.
 * @param {{family: string|null, variant: string|null, kind: string, auto: string}} next - the next run (`kind` is
 *   `cpu`, `cuda` or `mps`; `auto` is the device the server picks for "auto").
 * @returns {number|null} the median seconds per image and epoch, or null without such a run.
 */
export function pastRate(runs, next) {
  const rates = runs
    .filter((run) => run.state === "done" && run.family === next.family && run.variant === next.variant)
    .filter((run) => deviceKind(run.device ?? "", next.auto) === next.kind)
    .map(runRate)
    .filter((rate) => rate !== null)
    .slice(0, ESTIMATE_RUNS)
    .sort((a, b) => a - b);
  if (rates.length === 0) {
    return null;
  }
  const middle = Math.floor(rates.length / 2);
  return rates.length % 2 ? rates[middle] : (rates[middle - 1] + rates[middle]) / 2;
}

/**
 * Give the most seconds the next run should take.
 * @param {number|null} rate - seconds per image and epoch (`pastRate`).
 * @param {number} images - the images it will learn from.
 * @param {number} epochs - the epochs it is asked to run.
 * @returns {number|null} the seconds, or null without a rate or without images.
 */
export function estimateSeconds(rate, images, epochs) {
  if (rate === null || images <= 0 || epochs <= 0) {
    return null;
  }
  return rate * images * epochs;
}
