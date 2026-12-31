/**
 * The Tasks tab of the Data page: one table with a row per task (name, images, jobs, a progress bar, the creation
 * date and an "upload cut off" badge) and, when a row is opened, one row per job under it (images, progress, Label
 * and Show images). A task can be renamed, exported and deleted; a job can be labeled, shown and deleted (it opens the Label screen
 * scoped to it), and its state (new, in progress, completed) is set from a menu in its row; both can narrow the image grid.
 *
 * It follows the structure of tasks and jobs of CVAT: a project holds tasks, a task is read in jobs of a fixed
 * size. The jobs of a task are read when it is opened, so a project with thousands of jobs stays light, and only
 * the first ones are drawn until the person asks for more.
 * @module components/task-list
 */

import { ApiError, api, errorText, report } from "../shell/api.js";
import { el } from "../shell/dom.js";
import { formatDate, formatNumber } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { icon } from "../shell/icons.js";
import { hasLabelWork, labelableImages, progressFraction, progressSentence } from "../shell/progress.js";
import { createMenu } from "./menu.js";
import { readTaskJobs } from "./scope-bar.js";
import { deleteJobDialog, deleteTaskDialog, renameTaskDialog } from "./task-dialogs.js";
import { sectionHref } from "../shell/current-project.js";

const JOBS_SHOWN = 30;
const AUTO_OPEN_UP_TO = 3;  // with up to this many tasks a new task of several jobs shows its jobs at once

/**
 * Build a thin progress bar with its numbers.
 * @param {number} done - the images with a label.
 * @param {number} total - the images.
 * @param {string|null} [name] - what the bar measures (a task, a job, a type); null for the whole project.
 * @returns {HTMLElement} the bar (a `progressbar` named by its subject, with its text as the value text).
 */
export function progressBar(done, total, name = null) {
  const text = progressSentence(done, total);
  const fill = el("span", { class: "mini-bar-fill", style: `inline-size: ${progressFraction(done, total) * 100}%` });
  return el(
    "span",
    { class: `mini-bar${total > 0 && done === total ? " is-done" : ""}`, role: "progressbar", "aria-label": name === null ? t("ui.label.progress.title") : t("ui.progress.named", { name }), "aria-valuemin": "0", "aria-valuemax": String(total), "aria-valuenow": String(done), "aria-valuetext": text },
    fill,
  );
}

/**
 * Build the images cell of a task or a job: the figure under the column head, and the same count in words where
 * the head is hidden (a phone).
 * @param {number} count - the images.
 * @returns {HTMLElement} the `<td>`.
 */
export function imagesCell(count) {
  return el(
    "td",
    { class: "num cell-images" },
    el("span", { class: "images-figure", text: formatNumber(count) }),
    el("span", { class: "images-words", text: t("ui.data.count.images", { count, number: formatNumber(count) }) }),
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
 * Build the state of the panel: the options, what is known about the tasks, and the elements.
 * @param {Object} options - how it works (see `createTaskList`).
 * @returns {Object} the state.
 */
function createState(options) {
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
  return {
    ...options,
    /** @type {Object[]} */
    tasks: [],
    open: new Set(),
    jobs: new Map(),  // task id -> the answer of the jobs route
    shown: new Map(),  // task id -> how many jobs are drawn
    viewing: { task: null, job: null },
    loaded: false,
    failure: null,
    body,
    head,
    table,
    note,
    element,
  };
}

/**
 * Read the jobs of a task.
 * @param {Object} s - the state of the panel.
 * @param {number} id - the task id.
 * @returns {Promise<void>} resolves when they are kept (a failure is shown in a toast).
 */
async function loadJobs(s, id) {
  try {
    s.jobs.set(id, await s.readJobs(id));
  } catch (error) {
    report(error);
  }
}

/**
 * Build the badges of a task (an icon and a word, never colour alone).
 * @param {Object} task - the task.
 * @returns {HTMLElement[]} the badges.
 */
function badgesOf(task) {
  const badges = [notesChip(task.notes ?? 0)].filter(Boolean);
  if (task.incomplete) {
    badges.push(el("span", { class: "chip chip-warn", title: t("ui.tasks.incomplete_help") }, icon("warning"), t("ui.tasks.incomplete")));
  }
  if (task.open) {
    badges.push(el("span", { class: "chip chip-warn" }, t("ui.tasks.receiving")));
  }
  return badges;
}

/**
 * Build the chip of the open notes annotators left on the images of a task or a job.
 * @param {number} count - the open notes.
 * @returns {HTMLElement|null} the chip ("2" with the note icon, named "2 open notes"), or null without open notes.
 */
export function notesChip(count) {
  if (count <= 0) {
    return null;
  }
  const name = t("ui.notes.open_count", { count });
  return el("span", { class: "chip notes-chip", role: "img", title: name, "aria-label": name }, icon("note"), formatNumber(count));
}

/**
 * Build the progress cell: a thin bar and the number written next to it. The images kept to measure are not work to
 * label, so they are said on a line of their own (a task made only of them says only that, with an empty bar).
 * @param {number} done - the images with a label.
 * @param {number} images - the images of the task or the job.
 * @param {number} references - the images kept to measure.
 * @param {string} name - what the bar measures (the task or the job).
 * @returns {HTMLElement} the cell.
 */
function progressCell(done, images, references, name) {
  const total = labelableImages(images, references);
  const counted = total > 0 || references === 0;
  const text = counted ? progressSentence(done, total) : null;
  const kept = references > 0 ? el("span", { class: "progress-kept", text: t("ui.data.count.references", { number: formatNumber(references) }) }) : null;
  return el("td", { class: "cell-progress" }, progressBar(done, total, name), el("span", { class: "progress-text" }, text, kept));
}

const JOB_STATES = ["new", "in_progress", "done"];

/**
 * Save the state a person picked for a job; on a failure the list is read again so the menu shows the saved state.
 * @param {Object} s - the state of the panel.
 * @param {Object} task - the task.
 * @param {Object} job - the job (its `state` is updated when the API accepts).
 * @param {string} state - `new`, `in_progress` or `done`.
 * @returns {Promise<void>} resolves when saved.
 */
async function setJobState(s, task, job, state) {
  try {
    const answer = await api(`/api/projects/${s.project.id}/tasks/${task.id}/jobs/${job.n}`, { method: "PATCH", body: { state }, quiet: true });
    job.state = answer.state;
  } catch (error) {
    report(error);
    await loadJobs(s, task.id);
    paint(s);
  }
}

/**
 * Build the menu of the state of a job (new, in progress, completed), which the person sets.
 * @param {Object} s - the state of the panel.
 * @param {Object} task - the task.
 * @param {Object} job - the job.
 * @returns {HTMLSelectElement} the menu.
 */
function stateSelect(s, task, job) {
  const current = job.state ?? "new";
  return el(
    "select",
    {
      class: "input job-state",
      "data-key": `state-${task.id}-${job.n}`,
      "aria-label": t("ui.jobs.state.named", { task: task.name, job: job.n }),
      onchange: (event) => setJobState(s, task, job, event.target.value),
    },
    ...JOB_STATES.map((state) => el("option", { value: state, selected: state === current, text: t(`ui.jobs.state.${state}`) })),
  );
}

/**
 * Build the row of a job.
 * @param {Object} s - the state of the panel.
 * @param {Object} task - the task.
 * @param {{n: number, first: number, last: number, images: number, labeled: number, references?: number, notes?: number}} job - the job.
 * @returns {HTMLElement} the `<tr>`.
 */
function jobRow(s, task, job) {
  const viewingThis = s.viewing.task === task.id && s.viewing.job === job.n;
  return el(
    "tr",
    { class: `job-row${viewingThis ? " is-viewing" : ""}`, "data-job": String(job.n) },
    el("th", { scope: "row", class: "job-cell" }, el("span", { class: "job-name", text: t("ui.tasks.job.name", { n: job.n }) }), " ", el("span", { class: "muted job-range", text: t("ui.tasks.job.range", { first: formatNumber(job.first), last: formatNumber(job.last) }) }), job.notes ? " " : null, notesChip(job.notes ?? 0)),
    imagesCell(job.images),
    el("td", {}),
    progressCell(job.labeled, job.images, job.references ?? 0, `${task.name}, ${t("ui.tasks.job.name", { n: job.n })}`),
    el("td", {}, stateSelect(s, task, job)),
    el(
      "td",
      { class: "col-actions" },
      el("button", {
        type: "button",
        class: "btn btn-link btn-sm",
        "aria-label": t("ui.tasks.job.show_named", { task: task.name, job: job.n }),
        text: t("ui.tasks.job.show"),
        onclick: () => s.onShow(task, job.n),
      }),
      // the same Label button as the row of its task: the name says which job
      hasLabelWork(job.images, job.references ?? 0)
        ? el(
          "button",
          {
            type: "button",
            class: "btn btn-secondary btn-sm",
            "data-key": `label-${task.id}-${job.n}`,
            "aria-label": t("ui.tasks.job.label_named", { task: task.name, job: job.n }),
            onclick: () => labelJob(task.id, job.n),
          },
          icon("tag"),
          t("ui.project.tasks.label"),
        )
        : null,
      el(
        "button",
        {
          type: "button",
          class: "btn btn-ghost btn-icon btn-sm job-delete",
          "aria-label": t("ui.jobs.delete_named", { task: task.name, job: job.n }),
          title: t("ui.jobs.delete_named", { task: task.name, job: job.n }),
          onclick: () => deleteJobDialog({ projectId: s.project.id, task, job: job.n, onDeleted: () => changed(s) }),
        },
        icon("trash"),
      ),
    ),
  );
}

/**
 * Build a row with one cell as wide as the table, under a task.
 * @param {Node} child - what the cell holds.
 * @returns {HTMLElement} the `<tr>`.
 */
function wideRow(child) {
  return el("tr", { class: "job-row" }, el("td", { colspan: "6", class: "job-note" }, child));
}

/**
 * Draw more jobs of a task.
 * @param {Object} s - the state of the panel.
 * @param {number} id - the task id.
 * @param {number} limit - how many jobs are drawn now.
 */
function showMore(s, id, limit) {
  s.shown.set(id, limit + JOBS_SHOWN);
  paint(s);
}

/**
 * Build the rows under an opened task: a loading line, its jobs, and the button for more jobs.
 * @param {Object} s - the state of the panel.
 * @param {Object} task - the task.
 * @returns {HTMLElement[]} the rows.
 */
function jobRows(s, task) {
  const answer = s.jobs.get(task.id);
  if (!answer) {
    return [wideRow(el("span", { class: "muted", text: t("ui.loading") }))];
  }
  const limit = s.shown.get(task.id) ?? JOBS_SHOWN;
  const rows = answer.jobs.slice(0, limit).map((job) => jobRow(s, task, job));
  if (answer.jobs.length > limit) {
    rows.push(
      wideRow(
        el("button", {
          type: "button",
          class: "btn btn-secondary btn-sm",
          "data-key": `more-${task.id}`,
          text: t("ui.tasks.jobs_more", { count: answer.jobs.length - limit }),
          onclick: () => showMore(s, task.id, limit),
        }),
      ),
    );
  }
  return rows;
}

/**
 * Build the Label button of a task row; a task with nothing to label (only images kept to measure) gets a hidden copy
 * of it instead, so its other actions stay in the columns of the other rows (here and on Overview).
 * @param {Object} task - the task as the API gave it.
 * @returns {HTMLElement} the button, or its hidden copy.
 */
export function taskLabelButton(task) {
  if (!hasLabelWork(task.images, task.references ?? 0)) {
    return el("span", { class: "btn btn-secondary btn-sm is-placeholder", "aria-hidden": "true" }, icon("tag"), t("ui.project.tasks.label"));
  }
  return el("button", { type: "button", class: "btn btn-secondary btn-sm", "aria-label": t("ui.project.tasks.label_named", { name: task.name }), onclick: () => labelJob(task.id, null) }, icon("tag"), t("ui.project.tasks.label"));
}

/**
 * Build the row of one task.
 * @param {Object} s - the state of the panel.
 * @param {Object} task - the task as the API gave it.
 * @returns {HTMLElement} the `<tr>`.
 */
function taskRow(s, task) {
  const expanded = s.open.has(task.id);
  const viewingThis = s.viewing.task === task.id && s.viewing.job === null;
  const toggle = el(
    "button",
    {
      type: "button",
      class: "task-toggle",
      "data-key": `toggle-${task.id}`,
      "aria-expanded": String(expanded),
      title: expanded ? t("ui.tasks.hide_jobs") : t("ui.tasks.show_jobs"),
      onclick: () => toggleTask(s, task),
    },
    icon("down"),
    el("span", { class: "task-name", text: task.name }),
  );
  const menu = createMenu({
    label: t("ui.tasks.actions", { name: task.name }),
    items: [
      { label: t("ui.tasks.menu.rename"), icon: "edit", onSelect: () => renameTaskDialog({ projectId: s.project.id, task, onSaved: () => changed(s) }) },
      { label: t("ui.tasks.menu.export"), icon: "download", onSelect: () => s.onExport(task) },
      { label: t("ui.tasks.menu.delete"), icon: "trash", danger: true, onSelect: () => deleteTaskDialog({ projectId: s.project.id, task, onDeleted: () => changed(s) }) },
    ],
  });
  const size = task.job_size ? ` · ${t("ui.tasks.per_job", { size: task.job_size })}` : "";
  return el(
    "tr",
    { class: `task-row${expanded ? " is-open" : ""}${viewingThis ? " is-viewing" : ""}`, "data-task": String(task.id) },
    el("th", { scope: "row", class: "task-cell" }, toggle, ...badgesOf(task)),
    imagesCell(task.images),
    el("td", { class: "num", title: size.slice(3) || null, text: formatNumber(task.jobs) }),
    progressCell(task.labeled, task.images, task.references ?? 0, task.name),
    el("td", { class: "muted", text: formatDate(task.created) }),
    el(
      "td",
      { class: "col-actions" },
      el("button", { type: "button", class: "btn btn-link btn-sm", "aria-label": t("ui.tasks.show_named", { name: task.name }), text: t("ui.tasks.show"), onclick: () => s.onShow(task, null) }),
      taskLabelButton(task),
      menu,
    ),
  );
}

/**
 * Open or close the jobs of a task (they are read the first time).
 * @param {Object} s - the state of the panel.
 * @param {Object} task - the task.
 */
async function toggleTask(s, task) {
  if (s.open.has(task.id)) {
    s.open.delete(task.id);
    paint(s);
    return;
  }
  s.open.add(task.id);
  paint(s);
  if (!s.jobs.has(task.id)) {
    await loadJobs(s, task.id);
    if (!s.signal.aborted) {
      paint(s);
    }
  }
}

/**
 * Draw the table from the state, keeping the keyboard focus on the same control.
 * @param {Object} s - the state of the panel.
 */
function paint(s) {
  const key = document.activeElement?.closest?.(".tasks-panel") ? document.activeElement.dataset.key : undefined;
  const names = { task: t("ui.data.col.task"), images: t("ui.data.col.images"), jobs: t("ui.data.col.jobs"), progress: t("ui.data.col.progress"), created: t("ui.data.col.created") };
  for (const cell of s.head.children) {
    const name = cell.dataset.col;
    cell.replaceChildren(name === "actions" ? el("span", { class: "sr-only", text: t("ui.data.col.actions") }) : names[name]);
  }
  s.table.setAttribute("aria-label", t("ui.tasks.title"));
  s.note.textContent = s.failure ? errorText(s.failure) : s.loaded && s.tasks.length === 0 ? t("ui.tasks.none") : "";
  s.note.hidden = s.note.textContent === "";
  s.table.hidden = s.tasks.length === 0;
  s.body.replaceChildren(...s.tasks.flatMap((task) => [taskRow(s, task), ...(s.open.has(task.id) ? jobRows(s, task) : [])]));
  if (key) {
    s.body.querySelector(`[data-key="${key}"]`)?.focus();
  }
}

/**
 * Keep the tasks of an answer, opening a new one when there are few, and read the jobs of the open ones.
 * @param {Object} s - the state of the panel.
 * @param {Object[]} tasks - the tasks the API gave.
 * @returns {Promise<void>} resolves when the jobs are read.
 */
async function keepTasks(s, tasks) {
  const before = new Set(s.tasks.map((task) => task.id));
  s.tasks = tasks;
  for (const task of tasks) {
    if (!before.has(task.id) && tasks.length <= AUTO_OPEN_UP_TO && task.jobs > 1) {
      s.open.add(task.id);  // a few tasks: the jobs of a new one are what the person came for (a single job repeats its task)
    }
  }
  s.loaded = true;
  for (const id of [...s.open]) {
    if (tasks.some((task) => task.id === id)) {
      await loadJobs(s, id);
    } else {
      s.open.delete(id);
      s.jobs.delete(id);
    }
  }
}

/**
 * Read the tasks (and the jobs of the open ones) again and draw them.
 * @param {Object} s - the state of the panel.
 * @param {Object|null} [known] - the answer of `GET .../tasks` the page has just read, or null to read it.
 * @returns {Promise<Object[]>} the tasks.
 */
async function reload(s, known = null) {
  try {
    const answer = known ?? await api(`/api/projects/${s.project.id}/tasks?type=${encodeURIComponent(s.project.type)}`, { quiet: true });
    if (s.signal.aborted) {
      return s.tasks;
    }
    s.failure = null;
    await keepTasks(s, answer.tasks);
  } catch (error) {
    if (!(error instanceof ApiError)) {
      throw error;
    }
    s.failure = error;
  }
  if (!s.signal.aborted) {
    paint(s);
    s.onTasks(s.tasks);
  }
  return s.tasks;
}

/**
 * A task was renamed or deleted: read everything again and tell the page.
 * @param {Object} s - the state of the panel.
 */
async function changed(s) {
  await reload(s);
  s.onChanged();
}

/**
 * Mark the task or job whose images the grid shows.
 * @param {Object} s - the state of the panel.
 * @param {{task: number|null, job: number|null}} scope - the scope of the grid.
 */
function setViewing(s, scope) {
  s.viewing = scope;
  paint(s);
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
 * @param {Function} [options.readJobs] - reads the jobs of a task (default `readTaskJobs`), for a page that shares
 *   the reads with its scope bar.
 * @returns {Object} the panel: `element`, `reload(known)` (`known`: the answer of `GET .../tasks` just read, or
 *   null to read it), `tasks()`, `setViewing(scope)` and `refresh()`.
 */
export function createTaskList({ project, signal, onShow, onExport, onChanged, onTasks, readJobs = null }) {
  const s = createState({ project, signal, onShow, onExport, onChanged, onTasks });
  s.readJobs = readJobs ?? ((id) => readTaskJobs(project.id, project.type, id));
  paint(s);
  return {
    element: s.element,
    reload: (known = null) => reload(s, known),
    tasks: () => s.tasks,
    setViewing: (scope) => setViewing(s, scope),
    refresh: () => paint(s),
  };
}
