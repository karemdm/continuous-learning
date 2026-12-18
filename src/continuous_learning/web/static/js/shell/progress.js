/**
 * How the progress of labelling is counted and said, the same on every screen: the labeled images against the
 * images a person can label (the ones kept to measure the model are left out, see `labelableImages`), as
 * "59 of 128 labeled (46%)".
 * @module shell/progress
 */

import { formatNumber, formatPercent } from "./format.js";
import { t } from "./i18n.js";

/**
 * Give the share of the images that are labeled.
 * @param {number} labeled - images with a label.
 * @param {number} total - the images that can be labeled (`labelableImages`).
 * @returns {number} a fraction from 0 to 1 (0 when there are no images).
 */
export function progressFraction(labeled, total) {
  return total > 0 ? Math.min(1, labeled / total) : 0;
}

/**
 * Say the progress of labelling in words.
 * @param {number} labeled - images with a label.
 * @param {number} total - all the images.
 * @returns {string} for example "59 of 128 labeled (46%)".
 */
export function progressSentence(labeled, total) {
  return t("ui.label.progress.text", { count: total, labeled: formatNumber(labeled), total: formatNumber(total), percent: formatPercent(progressFraction(labeled, total)) });
}

/**
 * Count the images a person can still label: the images of the project less the ones that keep a hidden reference
 * label (those measure the model and are not work to be done).
 * @param {number} images - images of the project.
 * @param {number} references - images that have a reference label no person labeled.
 * @returns {number} the images to label (never below 0).
 */
export function labelableImages(images, references = 0) {
  return Math.max(0, images - references);
}

/**
 * Say that every labeled image counts, the ones that teach the model and the ones that only measure it, as one
 * sentence the same on every screen: "60 labeled: 30 teach, 30 only measure".
 * @param {number} images - all the images.
 * @param {number} labeled - images a person labeled (they teach the model).
 * @param {number} references - images that keep a reference label (they only measure the model).
 * @returns {string|null} the sentence, or null when no image only measures (the plain progress says it all).
 */
export function labeledSummary(images, labeled, references) {
  if (references <= 0) {
    return null;
  }
  const total = labeled + references;
  return t(total >= images ? "ui.labeled.summary.all" : "ui.labeled.summary.part", {
    total: formatNumber(total),
    images: formatNumber(images),
    teach: formatNumber(labeled),
    measure: formatNumber(references),
  });
}
