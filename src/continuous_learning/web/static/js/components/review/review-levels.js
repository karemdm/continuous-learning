/**
 * What every bar of suggestions shares, whatever the shape: the two ends of the slider ("Few and sure" and "Many and
 * risky") and the foot with the buttons of acceptance. The slider alone decides how many suggestions of the image are
 * shown: the level chips over the list pick the images, so the bar has no level toggles of its own. The button that
 * accepts the Likely suggestions in bulk names its reach: the job, the task or the project of the scope bar.
 * @module components/review/review-levels
 */

import { el } from "../../shell/dom.js";
import { t } from "../../shell/i18n.js";

/** The name of the button that accepts the Likely suggestions in bulk, by its reach. */
const BATCH_TEXTS = {
  job: "ui.likelybatch.button.job",
  task: "ui.likelybatch.button.task",
  project: "ui.likelybatch.button.project",
};

/**
 * Build the two ends of the slider into the state of the bar (`few` and `many`).
 * @param {Object} s - the state of the bar.
 */
export function buildEnds(s) {
  s.few = el("span", { class: "threshold-end" });
  s.many = el("span", { class: "threshold-end" });
}

/**
 * Write the words of the two ends of the slider.
 * @param {Object} s - the state of the bar (`few` and `many`).
 * @param {{few: string, many: string}} words - the text keys of the two ends.
 */
export function paintEnds(s, words) {
  s.few.textContent = t(words.few);
  s.many.textContent = t(words.many);
}

/**
 * Give the focus back to where it was before a question of the bar opened (Shift+A asks from the image).
 * @param {Object} s - the state of the bar (`askFrom`, the element that had the focus).
 */
export function returnFocus(s) {
  const from = s.askFrom;
  s.askFrom = null;
  if (from && from.isConnected && typeof from.focus === "function") {
    from.focus();
  }
}

/**
 * Name the button that accepts every Likely suggestion of the scope, with its reach.
 * @param {?{task: ?number, job: ?number}} scope - the task and job of the scope bar, or null for the whole project.
 * @returns {string} the text, e.g. "Accept all Likely (whole task)…".
 */
export function batchText(scope) {
  const reach = scope?.job != null ? "job" : scope?.task != null ? "task" : "project";
  return t(BATCH_TEXTS[reach]);
}
