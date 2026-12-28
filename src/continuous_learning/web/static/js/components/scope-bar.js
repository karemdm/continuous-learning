/**
 * The "Task" and "Job" selects of the Data grid: show the images of the whole project, of one task or of one of
 * its jobs. The job select appears once a task of two jobs or more is chosen; a project with a single task has no
 * Task select and lists the jobs of that task at once. It is the same filter the "Show images" buttons of the
 * Tasks panel set, so the two always agree.
 * @module components/scope-bar
 */

import { ApiError, api } from "../shell/api.js";
import { el } from "../shell/dom.js";
import { formatNumber } from "../shell/format.js";
import { t } from "../shell/i18n.js";

/** @typedef {{task: number|null, job: number|null}} Scope */

/** @type {Scope} */
export const WHOLE = { task: null, job: null };

/**
 * Turn a scope into the query parameters of the images list.
 * @param {Scope} scope - the scope.
 * @returns {Object<string, string>} `task` and `job` when set (a job without a task is dropped).
 */
export function scopeQuery(scope) {
  const query = {};
  if (scope.task !== null) {
    query.task = String(scope.task);
    if (scope.job !== null) {
      query.job = String(scope.job);
    }
  }
  return query;
}

/**
 * Give the task whose jobs the job select lists: the one in the scope or, when the project has a single task, that
 * task (the Task select is hidden then, so "All tasks" would filter nothing).
 * @param {Object} bar - the state of the bar (see `paintBar`).
 * @returns {number|null} the task, or null when the scope is the whole project of several tasks.
 */
function jobsTask(bar) {
  if (bar.current.task !== null) {
    return bar.current.task;
  }
  return bar.tasks.length === 1 ? bar.tasks[0].id : null;
}

/**
 * Tell what the ranges of the jobs of a task depend on: how many images and jobs it has.
 * @param {Object} bar - the state of the bar (see `paintBar`).
 * @param {number} task - the task.
 * @returns {string} the images and jobs of the task as the bar knows them, or "" while it does not know the task.
 */
function stampOf(bar, task) {
  const known = bar.tasks.find((item) => item.id === task);
  return known ? `${known.images}:${known.jobs}` : "";
}

/**
 * Draw the selects for the current scope.
 * @param {Object} bar - the state of the bar: its elements (`element`, `taskField`, `jobField`, `taskSelect`,
 *   `jobSelect`) and what it shows (`tasks`, `jobs`, `current`).
 */
function paintBar(bar) {
  bar.element.setAttribute("aria-label", t("ui.scope.label"));
  bar.taskField.querySelector("label").textContent = t("ui.scope.task");
  bar.jobField.querySelector("label").textContent = t("ui.scope.job");
  bar.taskSelect.replaceChildren(
    el("option", { value: "", text: t("ui.scope.all_tasks") }),
    ...bar.tasks.map((task) => el("option", { value: String(task.id), text: `${task.name} (${formatNumber(task.images)})` })),
  );
  bar.taskSelect.value = bar.current.task === null ? "" : String(bar.current.task);
  bar.taskField.hidden = bar.tasks.length === 1;  // one task: nothing to choose between
  bar.jobField.hidden = jobsTask(bar) === null || bar.jobs.length < 2;  // a single job is the whole task
  bar.jobSelect.replaceChildren(
    el("option", { value: "", text: t("ui.scope.all_jobs") }),
    ...bar.jobs.map((job) => el("option", { value: String(job.n), text: t("ui.scope.job_option", { n: job.n, first: formatNumber(job.first), last: formatNumber(job.last) }) })),
  );
  bar.jobSelect.value = bar.current.job === null ? "" : String(bar.current.job);
}

/**
 * Read the jobs of a task.
 * @param {string} projectId - the project.
 * @param {string} type - the annotation type (the route takes it for the progress of each job).
 * @param {number} task - the task.
 * @returns {Promise<Object>} the answer of the jobs route (`jobs`).
 */
export function readTaskJobs(projectId, type, task) {
  return api(`/api/projects/${projectId}/tasks/${task}/jobs?type=${encodeURIComponent(type)}`, { quiet: true });
}

/**
 * Read the jobs of the task in the scope (none for the whole project).
 * @param {Object} bar - the state of the bar (see `paintBar`), with `readJobs` and `serial` too.
 * @returns {Promise<void>} resolves when the job select has them.
 */
async function loadJobs(bar) {
  bar.serial += 1;
  const mine = bar.serial;
  bar.jobs = [];
  const task = jobsTask(bar);
  bar.readAt = task === null ? null : { task, stamp: stampOf(bar, task) };
  if (task !== null) {
    try {
      const answer = await bar.readJobs(task);
      if (mine === bar.serial) {
        bar.jobs = answer.jobs;
      }
    } catch (error) {
      if (!(error instanceof ApiError)) {
        throw error;
      }
      if (mine === bar.serial) {
        bar.readAt = null;  // nothing was read: the next tasks read tries again
      }
    }
  }
  if (mine === bar.serial) {
    paintBar(bar);
    bar.onJobs();
  }
}

/** Do nothing: the hook a caller leaves out. */
function ignore() {}

/**
 * Create the selects.
 * @param {Object} options - how they work.
 * @param {string} options.projectId - the project (its jobs are read for the job select).
 * @param {string} options.type - the annotation type (the jobs' progress is not used here, but the route takes it).
 * @param {Function} options.onChange - called with the new scope when the person changes a select.
 * @param {Function} [options.onJobs] - called once the job select has the jobs of the task read again.
 * @param {Function} [options.readJobs] - reads the jobs of a task (default `readTaskJobs`), for a page that shares
 *   the reads with its Tasks panel.
 * @returns {Object} the bar: `element`, `setTasks(tasks)`, `set(scope)` (no `onChange`), `scope()` and `refresh()`.
 */
export function createScopeBar({ projectId, type, onChange, onJobs = ignore, readJobs = null }) {
  const taskSelect = el("select", { class: "input select", id: "scope-task" });
  const jobSelect = el("select", { class: "input select", id: "scope-job" });
  const taskField = el("div", { class: "field scope-field" }, el("label", { class: "field-label", for: "scope-task" }), taskSelect);
  const jobField = el("div", { class: "field scope-field", hidden: true }, el("label", { class: "field-label", for: "scope-job" }), jobSelect);
  const element = el("div", { class: "scope-bar", role: "group" }, taskField, jobField);
  const bar = { element, taskField, jobField, taskSelect, jobSelect, tasks: [], jobs: [], current: WHOLE, serial: 0, readAt: null, onJobs };
  bar.readJobs = readJobs ?? ((task) => readTaskJobs(projectId, type, task));

  taskSelect.addEventListener("change", () => {
    bar.current = { task: taskSelect.value === "" ? null : Number(taskSelect.value), job: null };
    paintBar(bar);
    loadJobs(bar);
    onChange(bar.current);
  });
  jobSelect.addEventListener("change", () => {
    const job = jobSelect.value === "" ? null : Number(jobSelect.value);
    bar.current = job === null && bar.tasks.length === 1 ? WHOLE : { task: jobsTask(bar), job };
    onChange(bar.current);
  });
  paintBar(bar);
  return {
    element,
    /**
     * Give the bar the tasks of the project (after they were read or changed). A task that is gone ends the scope;
     * the jobs of the task that stays are read again when its images or jobs changed (moving images changes their ranges).
     * @param {Array<{id: number, name: string, images: number}>} next - the tasks.
     * @returns {boolean} true when the scope had to be cleared because its task is gone (the page reloads the grid).
     */
    setTasks(next) {
      bar.tasks = next;
      const gone = bar.current.task !== null && !next.some((task) => task.id === bar.current.task);
      if (gone) {
        bar.current = WHOLE;
        bar.jobs = [];
        bar.readAt = null;
      }
      paintBar(bar);
      const task = jobsTask(bar);
      const read = bar.readAt;  // the jobs on show (or on their way) were read for this task, as it was then
      const now = task === null ? "" : stampOf(bar, task);
      if (read !== null && read.task === task && read.stamp === "") {
        read.stamp = now;  // read before the tasks were known: what the tasks say now is what it was read for
      }
      const unchanged = read !== null && read.task === task && read.stamp === now;
      if (!gone && task !== null && !unchanged) {
        loadJobs(bar);
      }
      return gone;
    },
    /**
     * Show a scope without calling `onChange`.
     * @param {Scope} next - the scope.
     * @returns {Promise<void>} resolves when the job select has the jobs of the task.
     */
    set(next) {
      bar.current = next;
      paintBar(bar);
      return loadJobs(bar);
    },
    scope: () => bar.current,
    refresh: () => paintBar(bar),
  };
}
