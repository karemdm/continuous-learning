/**
 * The goal and the pace as quiet lines: the sentence of the classes under the goal, or of the Normal images for the
 * anomaly type (Label header, Models > Train), and the
 * sentences of the pace, an estimate worked out from the label times already stored (nothing about the person is
 * recorded). A line is only a note: it never blocks a button and never changes a label.
 * @module components/goal-status
 */

import { api } from "../shell/api.js";
import { el } from "../shell/dom.js";
import { formatDecimal, formatList, formatNumber } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { MIN_NORMAL_IMAGES } from "../shell/measure.js";
import { projectHref } from "../shell/routes.js";
import { ANOMALY, typePath } from "../shell/types.js";

/** The classes under the goal the line names; the others are counted ("and 4 more"). */
const NAMED_MAX = 3;

/**
 * Say which classes are under the goal.
 * @param {string[]} under - the names of the classes under the goal.
 * @param {number} goal - the images wanted per class.
 * @returns {string} "2 classes have fewer than 10 images to learn from: Cat and Dog." (the goal counts images that
 *   teach, also in a type of boxes or shapes, where an image has many objects), or that every class has them.
 */
function underText(under, goal) {
  const named = under.length > NAMED_MAX ? [...under.slice(0, NAMED_MAX), t("ui.goal.more", { count: formatNumber(under.length - NAMED_MAX) })] : under;
  const params = { count: under.length, goal, shown: formatNumber(goal), names: formatList(named) };
  return under.length === 0 ? t("ui.goal.met", params) : t("ui.goal.under", params);
}

/**
 * Say, after the classes under the goal, that no image is left to label and where more examples come from.
 * @param {{under: string[], left: number, kept: number}} status - the numbers (see `readStatus`).
 * @returns {string} the sentence with a space before it, or "" when every class has its examples or images are left.
 */
function noneLeftText({ under, left, kept }) {
  if (under.length === 0 || left !== 0) {
    return "";
  }
  return ` ${t(kept > 0 ? "ui.goal.none_left_kept" : "ui.goal.none_left")}`;
}

/**
 * Say what the anomaly type has to learn from: its Normal images against the least the suggestions need. The type
 * learns from Normal images only, so no other class is held to a goal.
 * @param {number} normal - the Normal images that teach.
 * @returns {string} "3 Normal images labeled, 5 needed for suggestions", or that they are enough.
 */
export function normalText(normal) {
  const params = { count: normal, shown: formatNumber(normal), minimum: formatNumber(MIN_NORMAL_IMAGES) };
  return normal < MIN_NORMAL_IMAGES ? t("ui.goal.anomaly.short", params) : t("ui.goal.anomaly.enough", params);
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
 * @param {Object|null} [known] - the summary of the labels the caller just read (it is not read a second time).
 * @returns {Promise<{goal: number, under: string[], classes: number, normal: number|null, pace: Object|null, left: number, kept: number}|null>}
 *   the numbers (`under`: the names of the classes under the goal, in the order of the project; `normal`: the images
 *   labeled Normal, for the anomaly type only; `left`: the images still to label; `kept`: the images kept to
 *   measure), or null when they cannot be read.
 */
async function readStatus(project, kept, known = null) {
  try {
    const base = typePath(project.id, project.type);
    const [goal, summary, pace] = await Promise.all([api(`${base}/goal`, { quiet: true }), known ?? api(`${base}/labels/summary`, { quiet: true }), kept.pace === undefined ? readPace(project) : kept.pace]);
    kept.pace = pace;
    const names = new Map((project.classes ?? []).map((item) => [item.id, item.name]));
    const teaching = summary.teaching_per_class;  // the images learning uses: a label accepted in a batch is not one
    const ids = [...names.keys(), ...Object.keys(teaching).filter((id) => !names.has(id))];
    const under = ids.filter((id) => id in teaching && teaching[id] < goal.per_class).map((id) => names.get(id) ?? id);
    const normalId = project.type === ANOMALY ? project.classes?.find((item) => item.reserved)?.id : undefined;
    const normal = normalId === undefined ? null : teaching[normalId] ?? 0;
    const reserved = summary.reference?.total ?? 0;
    const left = Math.max(0, summary.total_images - reserved - summary.labeled);
    return { goal: goal.per_class, under, classes: Object.keys(teaching).length, normal, pace, left, kept: reserved };
  } catch {
    return null;
  }
}

/**
 * Draw a quiet line again from the numbers now stored; the sentence of the goal ends with a link to Overview, where
 * the goal is set.
 * @param {Object} project - the project (`id` and `type`).
 * @param {HTMLElement} element - the line.
 * @param {boolean} withPace - add the pace after the sentence.
 * @param {{pace: Object|null|undefined}} kept - the pace read before.
 * @param {Object|null} [known] - the summary of the labels the caller just read.
 * @returns {Promise<void>} resolves when the line shows them (hidden when they cannot be read or there is no class).
 */
async function drawLine(project, element, withPace, kept, known = null) {
  const status = await readStatus(project, kept, known);
  const none = !status || status.classes === 0;
  const sentence = none ? "" : status.normal === null ? `${underText(status.under, status.goal)}${noneLeftText(status)}` : normalText(status.normal);
  const link = !none && status.normal === null ? [" ", el("a", { href: projectHref(project.id), text: t("ui.goal.field") })] : [];
  const pace = !none && withPace ? paceText(status.pace) : "";
  element.replaceChildren(sentence, ...link, pace ? ` ${pace}` : "");
  element.hidden = none;
}

/**
 * Create a quiet line about the goal (hidden until it has something to say, and when the type has no class).
 * @param {Object} project - the project (`id` and `type`).
 * @param {Object} [options] - how it reads.
 * @param {boolean} [options.withPace] - add the pace (an estimate) after the sentence.
 * @param {string} [options.className] - the CSS class of the element.
 * @returns {{element: HTMLElement, refresh: Function}} the element and `refresh(known)`, which reads the numbers again
 *   (or draws them from the summary of the labels the caller already read).
 */
export function createGoalLine(project, { withPace = false, className = "goal-line" } = {}) {
  const element = el("p", { class: `muted ${className}`, role: "note", hidden: true });
  const kept = { pace: withPace ? undefined : null };  // the note of Train never reads the pace
  return { element, refresh: (known = null) => drawLine(project, element, withPace, kept, known) };
}
