/**
 * The card "Progress" of Overview, the one table of the classes: for each class the images labeled now, the goal (one
 * number for every class, 10 until the person changes it), a bar and how many are missing; the classes under the goal
 * link to Label on that class; when no image is left to label, the row of the whole project links to Data to add
 * images (one link, not one per class). Its head links to the classes
 * in Settings. A line under the title says what is counted and what the goal sets. A goal is a plan, never a rule: nothing
 * waits for it and saving it never changes learning.
 * @module components/goal-card
 */

import { api, report } from "../shell/api.js";
import { sectionHref } from "../shell/current-project.js";
import { el } from "../shell/dom.js";
import { formatNumber } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { showToast } from "../shell/toast.js";
import { ANOMALY, typePath } from "../shell/types.js";
import { classSwatch, shownClassName } from "./class-chip.js";
import { daysLeftText, paceText, readPace } from "./goal-status.js";
import { damagedFile } from "./damaged-project.js";

const GOAL_MIN = 1;
const GOAL_MAX = 10000;

/**
 * Work out the progress of every class and of the project.
 * @param {Array<{id: string}>} classes - the classes of the type.
 * @param {Object<string, number>} counts - the images that teach per class id.
 * @param {number} goal - the images wanted per class.
 * @returns {{rows: Array<{item: Object, count: number, missing: number}>, done: number, total: number, missing: number}}
 *   the rows (an image counts only up to the goal), what the classes reach together, what they want together and
 *   what is missing.
 */
function goalProgress(classes, counts, goal) {
  const rows = classes.map((item) => {
    const count = counts[item.id] ?? 0;
    return { item, count, missing: Math.max(0, goal - count) };
  });
  const done = rows.reduce((sum, row) => sum + Math.min(row.count, goal), 0);
  return { rows, done, total: goal * classes.length, missing: rows.reduce((sum, row) => sum + row.missing, 0) };
}

/**
 * Tell whether every class held to the goal reached it, as the card "Progress" says "Goal reached" on each row.
 * @param {{type: string}} project - the project and the type worked on.
 * @param {Array<{id: string, reserved?: boolean}>} classes - the classes of the type.
 * @param {Object<string, number>} counts - the images that teach per class id.
 * @param {number} goal - the images wanted per class.
 * @returns {boolean} true when there is a class held to the goal and none misses an image.
 */
export function goalReached(project, classes, counts, goal) {
  const held = goalClasses(project, classes);
  return held.length > 0 && goalProgress(held, counts, goal).missing === 0;
}

/**
 * Give the classes held to the goal: the Normal class of the anomaly type (it learns from Normal images only), every
 * class of the other types.
 * @param {{type: string}} project - the project and the type worked on.
 * @param {Array<{reserved?: boolean}>} classes - the classes of the type.
 * @returns {Array<Object>} the classes the card measures against the goal.
 */
function goalClasses(project, classes) {
  return project.type === ANOMALY ? classes.filter((item) => item.reserved) : classes;
}

/**
 * Build a thin bar with its words.
 * @param {number} done - what is reached.
 * @param {number} total - what is wanted.
 * @param {string} name - what the bar measures (a class, or the whole project).
 * @returns {HTMLElement} the bar (a `progressbar` named by its subject, with its words as value text).
 */
function goalBar(done, total, name) {
  const fraction = total > 0 ? Math.min(1, done / total) : 0;
  return el(
    "span",
    { class: `mini-bar goal-bar${total > 0 && done >= total ? " is-done" : ""}`, role: "progressbar", "aria-label": `${t("ui.goal.title")}: ${name}`, "aria-valuemin": "0", "aria-valuemax": String(total), "aria-valuenow": String(Math.min(done, total)), "aria-valuetext": t("ui.goal.of", { count: formatNumber(done), goal: formatNumber(total) }) },
    el("span", { class: "mini-bar-fill", style: `inline-size: ${fraction * 100}%` }),
  );
}

/**
 * Open Label on the images of a class.
 * @param {string} classId - the class.
 */
function toLabel(classId) {
  window.location.hash = sectionHref("label", null, null, { class: classId });  // Label reads `?class=` as its class view
}

/**
 * Build the link of a class under the goal: Label on that class, none when no image is left to label (the row of the
 * whole project then links to Data).
 * @param {Object} item - the class.
 * @param {number|undefined} unlabeled - the images nobody labeled yet (undefined when not known).
 * @returns {HTMLElement|null} the link.
 */
function classLink(item, unlabeled) {
  if (unlabeled === 0) {
    return null;
  }
  return el("button", { type: "button", class: "btn btn-link btn-sm", "aria-label": `${t("ui.goal.label_class")}: ${shownClassName(item)}`, text: t("ui.goal.label_class"), onclick: () => toLabel(item.id) });
}

/**
 * Build the link to Data, where images are added or, when some are kept to measure, used as examples.
 * @param {number} [kept] - the images kept to measure (they teach nothing until used as examples).
 * @returns {HTMLElement} the link.
 */
function dataLink(kept = 0) {
  return el("a", { class: "btn btn-link btn-sm", href: sectionHref("data"), title: kept > 0 ? t("ui.goal.use_kept_help") : null, text: t(kept > 0 ? "ui.goal.use_kept" : "ui.next.images.action") });
}

/**
 * Say how many images are missing, and when no image is left to label, how many are kept to measure.
 * @param {number} missing - the images missing to reach the goal.
 * @param {number|undefined} unlabeled - the images nobody labeled yet (undefined when not known).
 * @param {number} kept - the images kept to measure.
 * @returns {string} the sentence.
 */
function missingText(missing, unlabeled, kept) {
  const count = formatNumber(missing);
  return unlabeled === 0 && kept > 0 ? t("ui.goal.missing_kept", { count, kept: formatNumber(kept), n: kept }) : t("ui.goal.missing", { count });
}

/**
 * Build the note of the row of the whole project: reached, or how many are missing with a link to Data when no image
 * is left to label.
 * @param {number} missing - the images missing to reach the goal of every class.
 * @param {number|undefined} unlabeled - the images nobody labeled yet (undefined when not known).
 * @param {number} kept - the images kept to measure.
 * @returns {HTMLElement[]} the note and, when it helps, the link.
 */
function projectNote(missing, unlabeled, kept) {
  if (missing === 0) {
    return [el("span", { class: "goal-ok", text: t("ui.goal.reached") })];
  }
  const note = el("span", { class: "goal-missing", text: missingText(missing, unlabeled, kept) });
  return unlabeled === 0 ? [note, dataLink(kept)] : [note];
}

/**
 * Build the row of one class.
 * @param {{item: Object, count: number, missing: number}} row - the numbers of the class.
 * @param {number} goal - the images wanted per class.
 * @param {number|undefined} unlabeled - the images nobody labeled yet (undefined when not known).
 * @param {boolean} alone - whether the class is the only one, so no row of the whole project says what is missing:
 *   the row then links to Data when no image is left to label.
 * @param {number} kept - the images kept to measure.
 * @returns {HTMLElement} the list item.
 */
function classRow({ item, count, missing }, goal, unlabeled, alone, kept) {
  const note = missing === 0 ? el("span", { class: "goal-ok", text: t("ui.goal.reached") }) : el("span", { class: "goal-missing", text: alone ? missingText(missing, unlabeled, kept) : t("ui.goal.missing", { count: formatNumber(missing) }) });
  const link = missing === 0 ? null : classLink(item, unlabeled) ?? (alone ? dataLink(kept) : null);
  return el(
    "li",
    { class: "goal-row" },
    el("span", { class: "goal-name" }, classSwatch(item), el("span", { class: "goal-name-text", text: shownClassName(item) })),
    el("span", { class: "goal-count num", text: count > goal ? t("ui.goal.over", { count: formatNumber(count), n: count, goal: formatNumber(goal) }) : t("ui.goal.of", { count: formatNumber(count), goal: formatNumber(goal) }) }),
    goalBar(count, goal, shownClassName(item)),
    el("span", { class: "goal-note" }, note, link),
  );
}

/**
 * Build the row of a defect of the anomaly type: its labeled images, without a goal (learning uses Normal images).
 * @param {Object} item - the defect class.
 * @param {number} count - its labeled images.
 * @returns {HTMLElement} the list item.
 */
function defectRow(item, count) {
  return el(
    "li",
    { class: "goal-row goal-defect" },
    el("span", { class: "goal-name" }, classSwatch(item), el("span", { class: "goal-name-text", text: shownClassName(item) })),
    el("span", { class: "goal-count num", text: t("ui.goal.labeled", { count: formatNumber(count), n: count }) }),
    el("span", { class: "goal-note muted", text: t("ui.goal.no_goal") }),
  );
}

/**
 * Build the form that changes the goal.
 * @param {number} goal - the goal now.
 * @param {Function} onSave - called with the new number.
 * @returns {HTMLElement} the form.
 */
function goalForm(goal, onSave) {
  const input = el("input", { type: "number", class: "input goal-input", id: "goal-per-class", title: t("ui.goal.field_help"), min: String(GOAL_MIN), max: String(GOAL_MAX), step: "1", inputmode: "numeric", value: String(goal) });
  const form = el(
    "form",
    { class: "goal-form", novalidate: true },
    el("label", { for: "goal-per-class", text: t("ui.goal.field"), title: t("ui.goal.field_help") }),
    input,
    el("button", { type: "submit", class: "btn btn-secondary btn-sm", text: t("ui.goal.save") }),
  );
  form.addEventListener("submit", (event) => {
    event.preventDefault();
    const value = Number(input.value);
    if (!Number.isInteger(value) || value < GOAL_MIN || value > GOAL_MAX) {
      showToast(t("ui.goal.invalid", { min: formatNumber(GOAL_MIN), max: formatNumber(GOAL_MAX) }), { kind: "error" });
      input.focus();
      return;
    }
    onSave(value);
  });
  return form;
}

/**
 * Build the lines of the pace (an estimate; none below 20 labels).
 * @param {Object|null|undefined} pace - the answer of `GET .../pace`.
 * @param {number} missing - the images missing to reach the goal.
 * @returns {HTMLElement[]} the lines (empty when there is no pace to show).
 */
function paceLines(pace, missing) {
  return [paceText(pace), daysLeftText(pace, missing)].filter(Boolean).map((text) => el("p", { class: "muted goal-pace", text }));
}

/**
 * Save a new goal and draw the card again.
 * @param {HTMLElement} host - the card.
 * @param {Object} data - what the card shows (see `drawGoalCard`).
 * @param {number} value - the new goal.
 * @returns {Promise<void>} resolves when the card shows it.
 */
async function saveGoal(host, data, value) {
  try {
    const saved = await api(`${typePath(data.project.id, data.project.type)}/goal`, { method: "PUT", body: { per_class: value }, quiet: true });
    showToast(t("ui.goal.saved"), { kind: "ok" });
    drawGoalCard(host, { ...data, goal: saved.per_class });
  } catch (error) {
    report(error);
  }
}

/**
 * Draw the card "Progress".
 * @param {HTMLElement} host - the element to fill (hidden when the type has no class).
 * @param {Object} data - what the card needs.
 * @param {Object} data.project - the project (`id` and `type`).
 * @param {Array<{id: string, name: string, color: string}>} data.classes - the classes of the type.
 * @param {Object<string, number>} data.counts - the images that teach per class id.
 * @param {number} data.goal - the images wanted per class.
 * @param {Object|null} [data.pace] - the answer of `GET .../pace` (the lines of the pace show with at least 20 labels).
 * @param {number} [data.unlabeled] - the images nobody labeled yet: at zero the row of the whole project links to Data.
 * @param {number} [data.kept] - the images kept to measure: the note then says that they teach nothing yet.
 */
export function drawGoalCard(host, data) {
  const { project, counts, goal, pace, unlabeled, kept = 0 } = data;
  // the anomaly type learns from Normal images only: the defects show their labeled images without a goal
  const classes = goalClasses(project, data.classes);
  const defects = project.type === ANOMALY ? data.classes.filter((item) => !item.reserved) : [];
  host.hidden = classes.length === 0;
  if (host.hidden) {
    host.replaceChildren();
    return;
  }
  const progress = goalProgress(classes, counts, goal);
  host.replaceChildren(
    el("div", { class: "section-head" }, el("h2", { class: "section-title", text: t("ui.goal.title") }), el("a", { class: "btn btn-link btn-sm", href: sectionHref("settings") }, t("ui.project.manage_classes")), goalForm(goal, (value) => saveGoal(host, data, value))),
    el(
      "div",
      { class: "goal-card" },
      el("p", { class: "muted goal-hint", text: t("ui.goal.hint") }),
      // with one class (the Normal images of anomaly) the whole project would repeat that class
      classes.length > 1 ? el(
        "div",
        { class: "goal-project" },
        el("span", { class: "goal-name-text", text: t("ui.goal.project") }),
        el("span", { class: "goal-count num", text: t("ui.goal.of", { count: formatNumber(progress.done), goal: formatNumber(progress.total) }) }),
        goalBar(progress.done, progress.total, t("ui.goal.project")),
        el("span", { class: "goal-note" }, ...projectNote(progress.missing, unlabeled, kept)),
      ) : null,
      ...paceLines(pace, progress.missing),
      el("ul", { class: "goal-list", "aria-label": t("ui.goal.title") }, ...progress.rows.map((row) => classRow(row, goal, unlabeled, classes.length === 1, kept)), ...defects.map((item) => defectRow(item, counts[item.id] ?? 0))),
    ),
  );
}

/**
 * Read the goal of the type worked on and the pace of labeling.
 * @param {Object} project - the project (`id` and `type`).
 * @returns {Promise<{goal: number, pace: Object|null}>} the images wanted per class (10 when the read fails: the card
 *   still shows) and the pace (null when it cannot be read).
 */
export async function readGoal(project) {
  const pace = readPace(project);
  try {
    return { goal: (await api(`${typePath(project.id, project.type)}/goal`, { quiet: true })).per_class, pace: await pace };
  } catch (error) {
    if (damagedFile(error) === null) {
      report(error);  // a damaged file is said once, by the page
    }
    return { goal: 10, pace: await pace };
  }
}
