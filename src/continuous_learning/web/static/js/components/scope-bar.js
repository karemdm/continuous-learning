/**
 * The "Task" and "Job" selects of the Data grid: show the images of the whole project, of one task or of one of
 * its jobs. The job select appears once a task is chosen. It is the same filter the "Show images" buttons of the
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
 * Create the selects.
 * @param {Object} options - how they work.
 * @param {string} options.projectId - the project (its jobs are read for the job select).
 * @param {string} options.type - the annotation type (the jobs' progress is not used here, but the route takes it).
 * @param {Function} options.onChange - called with the new scope when the person changes a select.
 * @returns {Object} the bar: `element`, `setTasks(tasks)`, `set(scope)` (no `onChange`), `scope()` and `refresh()`.
 */
export function createScopeBar({ projectId, type, onChange }) {
  /** @type {Array<{id: number, name: string, images: number}>} */
  let tasks = [];
  let jobs = [];
  /** @type {Scope} */
  let current = WHOLE;
  let serial = 0;
  const taskSelect = el("select", { class: "input select", id: "scope-task" });
  const jobSelect = el("select", { class: "input select", id: "scope-job" });
  const taskField = el("div", { class: "field scope-field" }, el("label", { class: "field-label", for: "scope-task" }), taskSelect);
  const jobField = el("div", { class: "field scope-field", hidden: true }, el("label", { class: "field-label", for: "scope-job" }), jobSelect);
  const element = el("div", { class: "scope-bar", role: "group" }, taskField, jobField);

  /**
   * Draw the selects for the current scope.
   */
  function paint() {
    element.setAttribute("aria-label", t("ui.scope.label"));
    taskField.querySelector("label").textContent = t("ui.scope.task");
    jobField.querySelector("label").textContent = t("ui.scope.job");
    taskSelect.replaceChildren(
      el("option", { value: "", text: t("ui.scope.all_tasks") }),
      ...tasks.map((task) => el("option", { value: String(task.id), text: `${task.name} (${formatNumber(task.images)})` })),
    );
    taskSelect.value = current.task === null ? "" : String(current.task);
    jobField.hidden = current.task === null;
    jobSelect.replaceChildren(
      el("option", { value: "", text: t("ui.scope.all_jobs") }),
      ...jobs.map((job) => el("option", { value: String(job.n), text: t("ui.scope.job_option", { n: job.n, first: formatNumber(job.first), last: formatNumber(job.last) }) })),
    );
    jobSelect.value = current.job === null ? "" : String(current.job);
  }

  /**
   * Read the jobs of the task in the scope (none for the whole project).
   * @returns {Promise<void>} resolves when the job select has them.
   */
  async function loadJobs() {
    serial += 1;
    const mine = serial;
    jobs = [];
    if (current.task !== null) {
      try {
        const answer = await api(`/api/projects/${projectId}/tasks/${current.task}/jobs?type=${encodeURIComponent(type)}`, { quiet: true });
        if (mine === serial) {
          jobs = answer.jobs;
        }
      } catch (error) {
        if (!(error instanceof ApiError)) {
          throw error;
        }
      }
    }
    if (mine === serial) {
      paint();
    }
  }

  taskSelect.addEventListener("change", () => {
    current = { task: taskSelect.value === "" ? null : Number(taskSelect.value), job: null };
    paint();
    loadJobs();
    onChange(current);
  });
  jobSelect.addEventListener("change", () => {
    current = { task: current.task, job: jobSelect.value === "" ? null : Number(jobSelect.value) };
    onChange(current);
  });
  paint();
  return {
    element,
    /**
     * Give the bar the tasks of the project (after they were read or changed). A task that is gone ends the scope.
     * @param {Array<{id: number, name: string, images: number}>} next - the tasks.
     * @returns {boolean} true when the scope had to be cleared because its task is gone (the page reloads the grid).
     */
    setTasks(next) {
      tasks = next;
      const gone = current.task !== null && !tasks.some((task) => task.id === current.task);
      if (gone) {
        current = WHOLE;
        jobs = [];
      }
      paint();
      return gone;
    },
    /**
     * Show a scope without calling `onChange`.
     * @param {Scope} next - the scope.
     * @returns {Promise<void>} resolves when the job select has the jobs of the task.
     */
    set(next) {
      current = next;
      paint();
      return loadJobs();
    },
    scope: () => current,
    refresh: paint,
  };
}
