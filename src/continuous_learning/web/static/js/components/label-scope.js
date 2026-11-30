/**
 * Labeling a part of the project: the numbers of a task or of one of its jobs, and the header strip that says
 * which job is open with the buttons for the previous and the next job.
 *
 * The Label screen is opened on a job from the Data page (`#/label/<task>/<job>`) or on the whole project
 * (`#/label`). With a job, the queue lists only its images (the `task` and `job` parameters of the images list), and
 * the progress counts only its images, so the person sees the job reach "all labeled".
 * @module components/label-scope
 */

import { api } from "../shell/api.js";
import { el } from "../shell/dom.js";
import { formatNumber } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { icon } from "../shell/icons.js";
import { scopeQuery } from "./scope-bar.js";
import { sectionHref } from "../shell/current-project.js";

const PAGE = 500;
/** Most images of a scope read one by one to count the classes (a bigger job shows the totals without classes). */
export const COUNT_LIMIT = 5000;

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
  let offset = 0;
  while (offset === 0 || offset < Math.min(total, COUNT_LIMIT)) {
    const page = await api(`/api/projects/${projectId}/images?${query}&offset=${offset}&limit=${PAGE}`, { quiet: true });
    total = page.total;
    for (const image of page.items) {
      if (image.label) {
        labeled += 1;
        perClass[image.label.class_id] = (perClass[image.label.class_id] ?? 0) + 1;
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
    return { total_images: total, labeled, unlabeled: total - labeled, per_class: {} };
  }
  return { total_images: total, labeled, unlabeled: total - labeled, per_class: perClass };
}

/**
 * Build the strip of the header that names the task and the job open on screen.
 * @param {Object} options - what to show.
 * @param {{name: string}} options.task - the task.
 * @param {number|null} options.job - the job number (null: the whole task).
 * @param {number[]} options.jobs - the job numbers of the task, in order.
 * @param {Function} options.onJob - called with a job number when the person goes to the previous or the next job.
 * @returns {HTMLElement} the strip (a group with the two buttons, the text and the link to the whole project).
 */
export function createScopeStrip({ task, job, jobs, onJob }) {
  const place = job === null ? -1 : jobs.indexOf(job);
  const text =
    job === null
      ? t("ui.label.scope.task", { task: task.name })
      : t("ui.label.scope.job", { task: task.name, job, position: formatNumber(place + 1), total: formatNumber(jobs.length) });
  const step = (offset, key, iconName) => {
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
  };
  return el(
    "div",
    { class: "label-scope", role: "group", "aria-label": t("ui.label.scope.label") },
    job === null ? null : step(-1, "ui.label.scope.previous", "back"),
    el("strong", { class: "label-scope-text", title: text, text }),
    job === null ? null : step(1, "ui.label.scope.next", "open"),
    el("a", { class: "btn btn-tertiary", href: sectionHref("label"), text: t("ui.label.scope.whole") }),
  );
}
