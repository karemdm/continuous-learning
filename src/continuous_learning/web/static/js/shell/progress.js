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
 * @param {string} [key] - the text: of all the images, or `ui.label.progress.rest` of the images to teach
 *   (those not kept to measure).
 * @returns {string} for example "59 of 128 labeled (46%)".
 */
export function progressSentence(labeled, total, key = "ui.label.progress.text") {
  return t(key, { count: total, labeled: formatNumber(labeled), total: formatNumber(total), percent: formatPercent(progressFraction(labeled, total)) });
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
 * Tell whether Label has something to open for a set of images: not when every one of them is kept to measure.
 * @param {number} images - images of the set.
 * @param {number} references - images of the set that have a reference label no person labeled.
 * @returns {boolean} false only for a set made of images kept to measure.
 */
export function hasLabelWork(images, references = 0) {
  return references === 0 || labelableImages(images, references) > 0;
}

/**
 * Say the progress of labelling with the images kept to measure apart, the same on every screen (Data, Overview,
 * the tasks and the Projects list, for every type): "20 of 92 labeled (22%) · 40 kept to measure" (Data writes the same
 * sentence from its own parts).
 * @param {number} images - all the images.
 * @param {number} labeled - images a person labeled (they teach the model).
 * @param {number} references - images that keep a reference label (they only measure the model).
 * @returns {string} the progress against the images a person can label, and the images kept to measure when
 *   there are some; when every image is kept to measure, only those (no "0 of 0 labeled").
 */
export function labeledSummary(images, labeled, references) {
  const total = labelableImages(images, references);
  const kept = t("ui.data.count.references", { number: formatNumber(references) });
  if (references > 0 && total === 0) return kept;
  const sentence = progressSentence(labeled, total);
  return references > 0 ? `${sentence} · ${kept}` : sentence;
}

/**
 * Say the progress of labelling in a cell of a Labeled column, on one line: "72 of 74 (97%)" (the column already says
 * "labeled"; `labeledSummary` gives the whole sentence for its tooltip).
 * @param {number} images - all the images.
 * @param {number} labeled - images a person labeled.
 * @param {number} references - images that keep a reference label.
 * @returns {string} the short count, or the whole sentence when no image is left to label.
 */
export function labeledShort(images, labeled, references) {
  const total = labelableImages(images, references);
  if (total === 0) {
    return labeledSummary(images, labeled, references);
  }
  return t("ui.projects.labeled_cell", { labeled: formatNumber(labeled), total: formatNumber(total), percent: formatPercent(progressFraction(labeled, total)) });
}
