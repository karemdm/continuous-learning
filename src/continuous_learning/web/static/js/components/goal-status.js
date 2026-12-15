/**
 * The goal and the pace as quiet lines: the sentence of the classes under the goal (Label header, Models > Train) and the
 * sentences of the pace, an estimate worked out from the label times already stored (nothing about the person is
 * recorded). A line is only a note: it never blocks a button and never changes a label.
 * @module components/goal-status
 */

import { api } from "../shell/api.js";
import { el } from "../shell/dom.js";
import { formatDecimal, formatNumber } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { typePath } from "../shell/types.js";

/**
 * Say how many classes are under the goal.
 * @param {number} under - the classes under the goal.
 * @param {number} goal - the images wanted per class.
 * @returns {string} "2 classes are under the goal of 10", or that every class reached it.
 */
export function underText(under, goal) {
  const params = { count: under, goal: formatNumber(goal) };
  return under === 0 ? t("ui.goal.met", params) : t("ui.goal.under", params);
}

/**
 * Say the pace.
 * @param {{enough: boolean, per_day: number|null, recent: number}|null} pace - the answer of `GET .../pace`.
 * @returns {string} "About 2.5 images a day over the last 7 days (an estimate)", or "" below 20 labels or when nothing was labeled in the window.
 */
export function paceText(pace) {
  return pace?.enough && pace.per_day !== null && pace.recent > 0 ? t("ui.goal.pace", { rate: formatDecimal(pace.per_day, 1), days: pace.window_days }) : "";
}

/**
 * Say the time left at the pace.
 * @param {{enough: boolean, per_day: number|null}|null} pace - the answer of `GET .../pace`.
 * @param {number} missing - the images still missing to reach the goal.
 * @returns {string} "About 3 days left at that pace (an estimate)", or "" with no pace or nothing missing.
 */
export function daysLeftText(pace, missing) {
  if (!pace?.enough || !pace.per_day || missing <= 0) {
    return "";
  }
  return t("ui.goal.days_left", { count: Math.max(1, Math.ceil(missing / pace.per_day)) });
}

/**
 * Read the pace of a project type (a failure is no pace: the line is only a help).
 * @param {Object} project - the project (`id` and `type`).
 * @returns {Promise<Object|null>} the pace, or null.
 */
export async function readPace(project) {
  try {
    return await api(`${typePath(project.id, project.type)}/pace`, { quiet: true });
  } catch {
    return null;
  }
}

/**
 * Read what the quiet lines need: the goal, the images per class and the pace.
 * @param {Object} project - the project (`id` and `type`).
 * @param {{pace: Object|null|undefined}} kept - the pace read before (it reads the recent label files, so it is read once per
 *   line, not at every refresh of the counts); `undefined` reads it now.
 * @returns {Promise<{goal: number, under: number, classes: number, pace: Object|null}|null>} the numbers, or null when they cannot be read.
 */
async function readStatus(project, kept) {
  try {
    const base = typePath(project.id, project.type);
    const [goal, summary, pace] = await Promise.all([api(`${base}/goal`, { quiet: true }), api(`${base}/labels/summary`, { quiet: true }), kept.pace === undefined ? readPace(project) : kept.pace]);
    kept.pace = pace;
    const under = Object.values(summary.per_class).filter((count) => count < goal.per_class).length;
    return { goal: goal.per_class, under, classes: Object.keys(summary.per_class).length, pace };
  } catch {
    return null;
  }
}

/**
 * Draw a quiet line again from the numbers now stored.
 * @param {Object} project - the project (`id` and `type`).
 * @param {HTMLElement} element - the line.
 * @param {boolean} withPace - add the pace after the sentence.
 * @param {{pace: Object|null|undefined}} kept - the pace read before.
 * @returns {Promise<void>} resolves when the line shows them (hidden when they cannot be read or there is no class).
 */
async function drawLine(project, element, withPace, kept) {
  const status = await readStatus(project, kept);
  const none = !status || status.classes === 0;
  element.textContent = none ? "" : [underText(status.under, status.goal), withPace ? paceText(status.pace) : ""].filter(Boolean).join(" ");
  element.hidden = none;
}

/**
 * Create a quiet line about the goal (hidden until it has something to say, and when the type has no class).
 * @param {Object} project - the project (`id` and `type`).
 * @param {Object} [options] - how it reads.
 * @param {boolean} [options.withPace] - add the pace (an estimate) after the sentence.
 * @param {string} [options.className] - the CSS class of the element.
 * @returns {{element: HTMLElement, refresh: Function}} the element and `refresh()`, which reads the numbers again.
 */
export function createGoalLine(project, { withPace = false, className = "goal-line" } = {}) {
  const element = el("p", { class: `muted ${className}`, role: "note", hidden: true });
  const kept = { pace: withPace ? undefined : null };  // the note of Train never reads the pace
  return { element, refresh: () => drawLine(project, element, withPace, kept) };
}
