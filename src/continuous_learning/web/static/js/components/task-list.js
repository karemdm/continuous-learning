/**
 * The Tasks tab of the Data page: one table with a row per task (name, images, jobs, a progress bar, the creation
 * date and an "upload cut off" badge) and, when a row is opened, one row per job under it (images, progress, Label
 * and Show images). A task can be renamed, exported and deleted; a job can be labeled, shown and deleted (it opens the Label screen
 * scoped to it) and both can narrow the image grid.
 *
 * It follows the structure of tasks and jobs of CVAT: a project holds tasks, a task is read in jobs of a fixed
 * size. The jobs of a task are read when it is opened, so a project with thousands of jobs stays light, and only
 * the first ones are drawn until the person asks for more.
 * @module components/task-list
 */

import { ApiError, api, errorText } from "../shell/api.js";
import { el } from "../shell/dom.js";
import { formatDate, formatNumber, formatPercent } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { icon } from "../shell/icons.js";
import { labelableImages, progressFraction, progressSentence } from "../shell/progress.js";
import { showToast } from "../shell/toast.js";
import { createMenu } from "./menu.js";
import { deleteJobDialog, deleteTaskDialog, renameTaskDialog } from "./task-dialogs.js";
import { sectionHref } from "../shell/current-project.js";

const JOBS_SHOWN = 30;
const AUTO_OPEN_UP_TO = 3;  // with up to this many tasks a new task shows its jobs at once

/**
 * Build a thin progress bar with its numbers.
 * @param {number} done - the images with a label.
 * @param {number} total - the images.
 * @returns {HTMLElement} the bar (a `progressbar` with its text as the value text).
 */
export function progressBar(done, total) {
  const text = progressSentence(done, total);
  const fill = el("span", { class: "mini-bar-fill", style: `inline-size: ${progressFraction(done, total) * 100}%` });
  return el(
    "span",
    { class: `mini-bar${total > 0 && done === total ? " is-done" : ""}`, role: "progressbar", "aria-valuemin": "0", "aria-valuemax": String(total), "aria-valuenow": String(done), "aria-valuetext": text },
    fill,
  );
}

/**
 * Open the Label screen on a job, or on a whole task.
 * @param {number} task - the task id.
 * @param {number|null} [job] - the job number, from 1 (null: every image of the task).
 */
export function labelJob(task, job = null) {
  window.location.hash = sectionHref("label", task, job);
}

/**
 * Create the panel.
 * @param {Object} options - how it works.
 * @param {{id: string, type: string}} options.project - the project and the annotation type worked on.
 * @param {AbortSignal} options.signal - aborted when the person leaves the page.
 * @param {Function} options.onShow - called with `(task, job)` (job null for the whole task) to narrow the grid.
 * @param {Function} options.onExport - called with the task to export it.
 * @param {Function} options.onChanged - called after a task was renamed or deleted (the grid reads the images again).
 * @param {Function} options.onTasks - called with the list of tasks every time it is read.
 * @returns {Object} the panel: `element`, `reload()`, `tasks()`, `setViewing(scope)` and `refresh()`.
 */
export function createTaskList({ project, signal, onShow, onExport, onChanged, onTasks }) {
  /** @type {Object[]} */
  let tasks = [];
  const open = new Set();
  const jobs = new Map();  // task id -> the answer of the jobs route
  const shown = new Map();  // task id -> how many jobs are drawn
  let viewing = { task: null, job: null };
  let loaded = false;
  let failure = null;

  const body = el("tbody", {});
  const head = el(
    "tr",
    {},
    el("th", { scope: "col", "data-col": "task" }),
    el("th", { scope: "col", class: "num", "data-col": "images" }),
    el("th", { scope: "col", class: "num", "data-col": "jobs" }),
    el("th", { scope: "col", "data-col": "progress" }),
    el("th", { scope: "col", "data-col": "created" }),
    el("th", { scope: "col", class: "col-actions", "data-col": "actions" }),
  );
  const table = el("table", { class: "table tasks-table" }, el("thead", {}, head), body);
  const note = el("p", { class: "muted", role: "status" });
  const element = el("div", { class: "tasks-panel" }, note, el("div", { class: "table-frame tasks-frame" }, table));

  /**
   * Read the jobs of a task.
   * @param {number} id - the task id.
   * @returns {Promise<void>} resolves when they are kept (a failure is shown in a toast).
   */
  async function loadJobs(id) {
    try {
      jobs.set(id, await api(`/api/projects/${project.id}/tasks/${id}/jobs?type=${encodeURIComponent(project.type)}`, { quiet: true }));
    } catch (error) {
      if (!(error instanceof ApiError)) {
        throw error;
      }
      showToast(errorText(error), { kind: "error" });
    }
  }

  /**
   * Build the badges of a task (an icon and a word, never colour alone).
   * @param {Object} task - the task.
   * @returns {HTMLElement[]} the badges.
   */
  function badgesOf(task) {
    const badges = [];
    if (task.incomplete) {
      badges.push(el("span", { class: "chip chip-warn", title: t("ui.tasks.incomplete_help") }, icon("warning"), t("ui.tasks.incomplete")));
    }
    if (task.open) {
      badges.push(el("span", { class: "chip chip-warn" }, t("ui.tasks.receiving")));
    }
    return badges;
  }

  /**
   * Build the progress cell: a thin bar and the number written next to it.
   * @param {number} done - the images with a label.
   * @param {number} total - the images.
   * @param {Node|string} text - what to write next to the bar.
   * @returns {HTMLElement} the cell.
   */
  function progressCell(done, total, text) {
    return el("td", { class: "cell-progress" }, progressBar(done, total), el("span", { class: "progress-text" }, text));
  }

  /**
   * Build the row of a job.
   * @param {Object} task - the task.
   * @param {{n: number, first: number, last: number, images: number, labeled: number, references?: number}} job - the job.
   * @returns {HTMLElement} the `<tr>`.
   */
  function jobRow(task, job) {
    const work = Math.max(0, job.images - (job.references ?? 0));  // the images a person can label (as in Overview)
    const done = work > 0 && job.labeled === work;
    const viewingThis = viewing.task === task.id && viewing.job === job.n;
    const text = done
      ? el("span", { class: "job-done" }, icon("check"), t("ui.tasks.done"))
      : t("ui.tasks.job.count", { labeled: formatNumber(job.labeled), total: formatNumber(work) });
    return el(
      "tr",
      { class: `job-row${viewingThis ? " is-viewing" : ""}`, "data-job": String(job.n) },
      el("th", { scope: "row", class: "job-cell" }, el("span", { class: "job-name", text: t("ui.tasks.job.name", { n: job.n }) }), " ", el("span", { class: "muted job-range", text: t("ui.tasks.job.range", { first: formatNumber(job.first), last: formatNumber(job.last) }) })),
      el("td", { class: "num", text: formatNumber(job.images) }),
      el("td", {}),
      progressCell(job.labeled, work, text),
      el("td", {}),
      el(
        "td",
        { class: "col-actions" },
        el("button", {
          type: "button",
          class: "btn btn-ghost btn-sm",
          "aria-label": t("ui.tasks.job.show_named", { task: task.name, job: job.n }),
          text: t("ui.tasks.job.show"),
          onclick: () => onShow(task, job.n),
        }),
        el("button", {
          type: "button",
          class: "btn btn-primary btn-sm",
          "data-key": `label-${task.id}-${job.n}`,
          "aria-label": t("ui.tasks.job.label_named", { task: task.name, job: job.n }),
          text: t("ui.tasks.job.label"),
          onclick: () => labelJob(task.id, job.n),
        }),
        createMenu({
          label: t("ui.jobs.actions", { task: task.name, job: job.n }),
          items: [
            { label: t("ui.jobs.menu.delete"), icon: "trash", danger: true, onSelect: () => deleteJobDialog({ projectId: project.id, task, job: job.n, onDeleted: changed }) },
          ],
        }),
      ),
    );
  }

  /**
   * Build the rows under an opened task: a loading line, its jobs, and the button for more jobs.
   * @param {Object} task - the task.
   * @returns {HTMLElement[]} the rows.
   */
  function jobRows(task) {
    const answer = jobs.get(task.id);
    const wide = (child) => el("tr", { class: "job-row" }, el("td", { colspan: "6", class: "job-note" }, child));
    if (!answer) {
      return [wide(el("span", { class: "muted", text: t("ui.loading") }))];
    }
    const limit = shown.get(task.id) ?? JOBS_SHOWN;
    const rows = answer.jobs.slice(0, limit).map((job) => jobRow(task, job));
    if (answer.jobs.length > limit) {
      rows.push(
        wide(
          el("button", {
            type: "button",
            class: "btn btn-secondary btn-sm",
            "data-key": `more-${task.id}`,
            text: t("ui.tasks.jobs_more", { count: answer.jobs.length - limit }),
            onclick: () => {
              shown.set(task.id, limit + JOBS_SHOWN);
              paint();
            },
          }),
        ),
      );
    }
    return rows;
  }

  /**
   * Build the row of one task.
   * @param {Object} task - the task as the API gave it.
   * @returns {HTMLElement} the `<tr>`.
   */
  function taskRow(task) {
    const expanded = open.has(task.id);
    const viewingThis = viewing.task === task.id && viewing.job === null;
    const toggle = el(
      "button",
      {
        type: "button",
        class: "task-toggle",
        "data-key": `toggle-${task.id}`,
        "aria-expanded": String(expanded),
        title: expanded ? t("ui.tasks.hide_jobs") : t("ui.tasks.show_jobs"),
        onclick: () => toggleTask(task),
      },
      icon("down"),
      el("span", { class: "task-name", text: task.name }),
    );
    const menu = createMenu({
      label: t("ui.tasks.actions", { name: task.name }),
      items: [
        { label: t("ui.tasks.menu.rename"), icon: "edit", onSelect: () => renameTaskDialog({ projectId: project.id, task, onSaved: changed }) },
        { label: t("ui.tasks.menu.export"), icon: "download", onSelect: () => onExport(task) },
        { label: t("ui.tasks.menu.delete"), icon: "trash", danger: true, onSelect: () => deleteTaskDialog({ projectId: project.id, task, onDeleted: changed }) },
      ],
    });
    const work = labelableImages(task.images, task.references ?? 0);  // not the images kept to measure, as the jobs
    const size = task.job_size ? ` · ${t("ui.tasks.per_job", { size: task.job_size })}` : "";
    return el(
      "tr",
      { class: `task-row${expanded ? " is-open" : ""}${viewingThis ? " is-viewing" : ""}`, "data-task": String(task.id) },
      el("th", { scope: "row", class: "task-cell" }, toggle, ...badgesOf(task)),
      el("td", { class: "num", text: formatNumber(task.images) }),
      el("td", { class: "num", title: size.slice(3) || null, text: formatNumber(task.jobs) }),
      progressCell(task.labeled, work, formatPercent(progressFraction(task.labeled, work))),
      el("td", { class: "muted", text: formatDate(task.created) }),
      el(
        "td",
        { class: "col-actions" },
        el("button", { type: "button", class: "btn btn-ghost btn-sm", "aria-label": t("ui.tasks.show_named", { name: task.name }), text: t("ui.tasks.show"), onclick: () => onShow(task, null) }),
        menu,
      ),
    );
  }

  /**
   * Open or close the jobs of a task (they are read the first time).
   * @param {Object} task - the task.
   */
  async function toggleTask(task) {
    if (open.has(task.id)) {
      open.delete(task.id);
      paint();
      return;
    }
    open.add(task.id);
    paint();
    if (!jobs.has(task.id)) {
      await loadJobs(task.id);
      if (!signal.aborted) {
        paint();
      }
    }
  }

  /**
   * Draw the table from the state, keeping the keyboard focus on the same control.
   */
  function paint() {
    const key = document.activeElement?.closest?.(".tasks-panel") ? document.activeElement.dataset.key : undefined;
    const names = { task: t("ui.data.col.task"), images: t("ui.data.col.images"), jobs: t("ui.data.col.jobs"), progress: t("ui.data.col.progress"), created: t("ui.data.col.created") };
    for (const cell of head.children) {
      const name = cell.dataset.col;
      cell.replaceChildren(name === "actions" ? el("span", { class: "sr-only", text: t("ui.data.col.actions") }) : names[name]);
    }
    table.setAttribute("aria-label", t("ui.tasks.title"));
    note.textContent = failure ? errorText(failure) : loaded && tasks.length === 0 ? t("ui.tasks.none") : "";
    note.hidden = note.textContent === "";
    table.hidden = tasks.length === 0;
    body.replaceChildren(...tasks.flatMap((task) => [taskRow(task), ...(open.has(task.id) ? jobRows(task) : [])]));
    if (key) {
      body.querySelector(`[data-key="${key}"]`)?.focus();
    }
  }

  /**
   * Read the tasks (and the jobs of the open ones) again and draw them.
   * @returns {Promise<Object[]>} the tasks.
   */
  async function reload() {
    try {
      const answer = await api(`/api/projects/${project.id}/tasks?type=${encodeURIComponent(project.type)}`, { quiet: true });
      if (signal.aborted) {
        return tasks;
      }
      failure = null;
      const before = new Set(tasks.map((task) => task.id));
      tasks = answer.tasks;
      for (const task of tasks) {
        if (!before.has(task.id) && tasks.length <= AUTO_OPEN_UP_TO) {
          open.add(task.id);  // a few tasks: the jobs of a new one are what the person came for
        }
      }
      loaded = true;
      for (const id of [...open]) {
        if (tasks.some((task) => task.id === id)) {
          await loadJobs(id);
        } else {
          open.delete(id);
          jobs.delete(id);
        }
      }
    } catch (error) {
      if (!(error instanceof ApiError)) {
        throw error;
      }
      failure = error;
    }
    if (!signal.aborted) {
      paint();
      onTasks(tasks);
    }
    return tasks;
  }

  /**
   * A task was renamed or deleted: read everything again and tell the page.
   */
  async function changed() {
    await reload();
    onChanged();
  }

  paint();
  return {
    element,
    reload,
    tasks: () => tasks,
    /**
     * Mark the task or job whose images the grid shows.
     * @param {{task: number|null, job: number|null}} scope - the scope of the grid.
     */
    setViewing(scope) {
      viewing = scope;
      paint();
    },
    refresh: paint,
  };
}
