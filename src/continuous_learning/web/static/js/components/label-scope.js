/**
 * Labeling a part of the project: the numbers of a task or of one of its jobs, the header strip that says
 * which job is open with the buttons for the previous and the next job, and the scope that is kept for each project.
 *
 * The Label screen is opened on the whole project (`#/p/<id>/label`), on a task (`#/p/<id>/label/<task>`) or on a job
 * (`#/p/<id>/label/<task>/<job>`); the header has the Task and Job selects to change it, and the choice is kept per
 * project so Label opens where the person left it. With a job, the queue lists only its images (the `task` and `job` parameters of the images list), and
 * the progress counts only its images, so the person sees the job reach "all labeled".
 * @module components/label-scope
 */

import { api, errorText } from "../shell/api.js";
import { el } from "../shell/dom.js";
import { t } from "../shell/i18n.js";
import { icon } from "../shell/icons.js";
import { labelableImages } from "../shell/progress.js";
import { projectHref } from "../shell/routes.js";
import { showToast } from "../shell/toast.js";
import { readLabelSummary, summaryQuery } from "./review-scope.js";
import { scopeQuery } from "./scope-bar.js";

const PAGE = 500;
const PROJECT = "project";
/** Most images of a scope read one by one to count the classes (a bigger job shows the totals without classes). */
const COUNT_LIMIT = 5000;

/**
 * Show why Label could not open: the message, a way out and no keyboard shortcuts (there is nothing to label). When
 * the address named a task or a job that is not there, the way out is the Label of the same project, so the person
 * keeps the project; otherwise it stays "Go to Projects".
 * @param {HTMLElement} root - the page (the cloned `view-label` template).
 * @param {string} message - the text of the error.
 * @param {string} projectId - the project of the address.
 * @param {boolean} scoped - true when the address named a task or a job.
 */
export function showLabelError(root, message, projectId, scoped) {
  root.querySelector("#label-error-text").textContent = message;
  root.querySelector("#label-error").hidden = false;
  if (scoped) {
    const link = root.querySelector("#label-error-link");
    link.href = projectHref(projectId, "label");
    link.dataset.i18n = "ui.next.open_label";
    link.textContent = t("ui.next.open_label");
  }
}

/**
 * Write a scope as the text kept in the browser.
 * @param {{task: number|null, job: number|null}} scope - the scope (task null: the whole project).
 * @returns {string} "project", "<task>" or "<task>/<job>".
 */
export function formatScope(scope) {
  if (scope.task === null) {
    return PROJECT;
  }
  return scope.job === null ? String(scope.task) : `${scope.task}/${scope.job}`;
}

/**
 * Read the text kept by `formatScope`.
 * @param {string|null} text - what was kept.
 * @returns {{task: number, job: number|null}|null} the task or job to open again, or null (nothing kept, the whole
 *   project, or a text that is not a scope).
 */
export function parseScope(text) {
  const found = /^(\d+)(?:\/(\d+))?$/.exec(text ?? "");
  return found ? { task: Number(found[1]), job: found[2] === undefined ? null : Number(found[2]) } : null;
}

/**
 * Tell whether a task (and its job) still exists.
 * @param {string} projectId - the project.
 * @param {string} type - the annotation type.
 * @param {{task: number, job: number|null}} scope - the scope to check.
 * @param {Array<{id: number}>} tasks - the tasks of the project.
 * @returns {Promise<boolean>} true when the task is there and, for a job, the job too.
 */
export async function scopeExists(projectId, type, scope, tasks) {
  if (!tasks.some((task) => task.id === scope.task)) {
    return false;
  }
  if (scope.job === null) {
    return true;
  }
  try {
    const listing = await api(`/api/projects/${projectId}/tasks/${scope.task}/jobs?type=${encodeURIComponent(type)}`, { quiet: true });
    return listing.jobs.some((job) => job.n === scope.job);
  } catch (error) {
    return false;
  }
}

/**
 * Tell whether an image of the list has a label in the annotation type: a class (classification) or the complete
 * mark (boxes and regions), as the server counts the labeled ones; objects without the mark are in progress.
 * @param {{label: ?Object, boxes: ?number, complete: ?boolean}} image - the item of the images list.
 * @returns {boolean} true when the image is labeled.
 */
export function hasLabel(image) {
  return Boolean(image.label) || Boolean(image.complete);
}

/**
 * Read the numbers of the whole project in the shape of the labels summary, counted like a task or a job: against
 * the images a person can label (those kept to measure are not work), so every screen says the same thing.
 * @param {string} base - the path of the annotation type of the project (`/api/projects/<id>/<type>`).
 * @returns {Promise<{total_images: number, labeled: number, unlabeled: number, per_class: Object<string, number>}>}
 *   the summary with `total_images` and `unlabeled` counted without the images kept to measure.
 */
export async function readProjectSummary(base) {
  return projectNumbers(await api(`${base}/labels/summary`, { quiet: true }));
}

/**
 * Count an answer of the labels summary like a task or a job: against the images a person can label.
 * @param {Object} summary - the answer of `GET .../labels/summary`.
 * @returns {Object} the answer with `total_images` and `unlabeled` counted without the images kept to measure.
 */
function projectNumbers(summary) {
  const work = labelableImages(summary.total_images, summary.reference?.total ?? 0);
  return { ...summary, total_images: work, unlabeled: Math.max(0, work - summary.labeled), kept: summary.reference?.total ?? 0 };
}

/**
 * Tell which sentence the Label screen shows when there is nothing to label: a project whose images are all kept to
 * measure has images, so it must not say that it has none.
 * @param {{kept?: number}} summary - the numbers of the screen (`readOpening`).
 * @returns {string} the key of the sentence.
 */
export function noWorkKey(summary) {
  return (summary.kept ?? 0) > 0 ? "ui.label.all_kept" : "ui.label.no_images";
}

/**
 * Read the numbers a Label screen opens with, asking `labels/summary` once. On the whole project one
 * answer holds both the numbers of the project and the review of the screen, since the classes and the images kept
 * to measure change only its `suggestions` and `status`; on a task or a job the numbers come from its images and the
 * review from the summary of the scope.
 * @param {string} base - the path of the annotation type of the project (`typePath`).
 * @param {{id: string, type: string}} project - the project, with the annotation type worked on.
 * @param {{task: number, job: number|null}|null} scope - the task or the job, or null for the whole project.
 * @param {string[]} classIds - the classes the review counts (none: every class).
 * @param {boolean} includeHeld - count the images kept to measure in the review too.
 * @returns {Promise<{summary: Object, review: Object|null}>} the numbers, as `readProjectSummary` and
 *   `readScopeSummary` give them, and the answer the review reads (null when it could not be read); rejects when the
 *   numbers cannot be read.
 */
export async function readOpening(base, project, scope, classIds, includeHeld) {
  if (scope) {
    const [summary, review] = await Promise.all([readScopeSummary(project.id, project.type, scope), readLabelSummary(base, scope, classIds, includeHeld)]);
    return { summary, review };
  }
  const answer = await api(`${base}/labels/summary?${summaryQuery(null, classIds, includeHeld)}`, { quiet: true });
  return { summary: projectNumbers(answer), review: answer };
}

/**
 * Read the numbers of a task or of one of its jobs in the shape of the labels summary of a type.
 * @param {string} projectId - the project.
 * @param {string} type - the annotation type whose labels are counted.
 * @param {{task: number, job: number|null}} scope - the task and, optionally, the job.
 * @returns {Promise<{total_images: number, labeled: number, unlabeled: number, per_class: Object<string, number>}>}
 *   the totals and the images per class id (empty for a scope of more than `COUNT_LIMIT` images, whose totals
 *   come from the jobs route).
 */
export async function readScopeSummary(projectId, type, scope) {
  const query = new URLSearchParams({ state: "all", type, ...scopeQuery(scope) });
  const perClass = {};
  let total = 0;
  let labeled = 0;
  let references = 0;  // images that keep a hidden reference label: they measure, they are not work
  let offset = 0;
  while (offset === 0 || offset < Math.min(total, COUNT_LIMIT)) {
    const page = await api(`/api/projects/${projectId}/images?${query}&offset=${offset}&limit=${PAGE}`, { quiet: true });
    total = page.total;
    for (const image of page.items) {
      if (hasLabel(image)) {
        labeled += 1;
        if (image.label) {
          perClass[image.label.class_id] = (perClass[image.label.class_id] ?? 0) + 1;
        }
      } else if (image.reference && !image.reference.seen) {
        references += 1;
      }
    }
    offset += page.items.length;
    if (page.items.length === 0) {
      break;
    }
  }
  if (total > COUNT_LIMIT) {
    const listing = await api(`/api/projects/${projectId}/tasks/${scope.task}/jobs?type=${encodeURIComponent(type)}`, { quiet: true });
    const wanted = scope.job === null ? listing.jobs : listing.jobs.filter((job) => job.n === scope.job);
    labeled = wanted.reduce((sum, job) => sum + job.labeled, 0);
    references = wanted.reduce((sum, job) => sum + (job.references ?? 0), 0);
    const work = labelableImages(total, references);
    return { total_images: work, labeled, unlabeled: work - labeled, per_class: {}, kept: references };
  }
  const work = labelableImages(total, references);
  return { total_images: work, labeled, unlabeled: work - labeled, per_class: perClass, kept: references };
}

/**
 * Build one step button of the job strip.
 * @param {{jobs: number[], place: number, onJob: Function}} strip - the jobs, the place of the open one and what to
 *   call with a job number.
 * @param {number} offset - -1 for the previous job, 1 for the next.
 * @param {string} key - the key of the label.
 * @param {string} iconName - the icon.
 * @returns {HTMLElement} the button (disabled when there is no job on that side).
 */
function stepButton({ jobs, place, onJob }, offset, key, iconName) {
  const target = jobs[place + offset];
  return el(
    "button",
    {
      type: "button",
      class: "btn btn-secondary btn-icon",
      "aria-label": t(key),
      title: t(key),
      disabled: target === undefined,
      onclick: () => onJob(target),
    },
    icon(iconName),
  );
}

/**
 * Tell whether the job open on screen can be marked completed: it is not yet, and every image of it is labeled.
 * @param {Object} s - the state of the screen (`scope`, `scopeInfo` and `summary`).
 * @returns {boolean} true when "Mark job completed" is offered.
 */
export function canFinishJob(s) {
  if (s.scope?.job == null || !s.scopeInfo) {
    return false;
  }
  const done = s.scopeInfo.states?.[s.scope.job] === "done";
  return !done && (s.summary?.total_images ?? 0) > 0 && s.summary.unlabeled === 0;
}

/**
 * Show "Mark job completed" when the counts allow it (after each read of the counts of the screen).
 * @param {Object} s - the state of the screen (`root`).
 */
export function syncJobFinish(s) {
  const button = s.root?.querySelector(".label-scope-finish");
  if (button) {
    button.hidden = !canFinishJob(s);
  }
}

/**
 * Mark the job open on screen completed, as Data > Tasks does, and draw the strip again.
 * @param {Object} s - the state of the screen (`project`, `scope`, `scopeInfo`).
 * @param {Function} repaint - draws the strip again, `(s)`.
 * @returns {Promise<void>} resolves when saved (a failure is said in a toast and nothing changes).
 */
export async function finishJob(s, repaint) {
  const { task, job } = s.scope;
  try {
    const answer = await api(`/api/projects/${s.project.id}/tasks/${task}/jobs/${job}`, { method: "PATCH", body: { state: "done" }, quiet: true });
    s.scopeInfo.states[job] = answer.state;
    repaint(s);
    showToast(t("ui.label.scope.finished", { job }), { kind: "success" });
  } catch (error) {
    showToast(errorText(error), { kind: "error" });
  }
}

/**
 * Build the strip of the header for the job open on screen (the Task and Job selects next to it name it): the
 * buttons for the previous and the next job, the state of the job and, once every image of it is labeled, "Mark
 * job completed".
 * @param {Object} options - what to show.
 * @param {{name: string}} options.task - the task.
 * @param {number} options.job - the job number.
 * @param {number[]} options.jobs - the job numbers of the task, in order.
 * @param {string} options.state - the state of the job (`new`, `in_progress` or `done`).
 * @param {boolean} options.canFinish - true to offer "Mark job completed".
 * @param {Function} options.onJob - called with a job number when the person goes to the previous or the next job.
 * @param {Function} options.onFinish - called when the person marks the job completed.
 * @returns {HTMLElement} the strip (a group with the two buttons, the state and the finish button).
 */
export function createScopeStrip({ task, job, jobs, state, canFinish, onJob, onFinish }) {
  const place = jobs.indexOf(job);
  const strip = { jobs, place, onJob };
  const step = (offset, key, iconName) => stepButton(strip, offset, key, iconName);
  const named = t("ui.jobs.state.named", { task: task.name, job });
  return el(
    "div",
    { class: "label-scope", role: "group", "aria-label": t("ui.label.scope.label") },
    step(-1, "ui.label.scope.previous", "back"),
    el("span", { class: `chip label-scope-state is-${state}`, title: named, "aria-label": `${named}: ${t(`ui.jobs.state.${state}`)}`, text: t(`ui.jobs.state.${state}`) }),
    step(1, "ui.label.scope.next", "open"),
    el("button", { type: "button", class: "btn btn-secondary btn-sm label-scope-finish", hidden: !canFinish, onclick: onFinish }, icon("check"), el("span", { text: t("ui.label.scope.finish") })),
  );
}
