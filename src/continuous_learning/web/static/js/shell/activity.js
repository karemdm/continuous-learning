/**
 * The activity button of the top bar: how many jobs of the queue are running or waiting, and, in a panel, only those
 * jobs (what and which step, which project, how far in that step, with Cancel) and a link to the Activity page
 * (`pages/activity.js`), where the history, the filters and the versions live. With nothing running the button opens
 * that page directly. It asks `GET /api/jobs` every few seconds while the page is visible; a failed request is
 * ignored, the next one tries again.
 * @module shell/activity
 */

import { createPopover } from "../components/popover.js";
import { api, codeText, quietly } from "./api.js";
import { el } from "./dom.js";
import { formatDate, formatDuration, formatNumber } from "./format.js";
import { hasText, t } from "./i18n.js";
import { cancelJob } from "./poll.js";
import { modelsHref, projectHref } from "./routes.js";

const EVERY_MS = 3000;
/** The states of a job that is not finished. */
export const ACTIVE = ["queued", "running"];
const MAX_ROWS = 30;
/** The chips of the list and the states each one keeps. */
export const FILTERS = { all: null, active: ACTIVE, done: ["done"], failed: ["failed", "cancelled"], versions: [] };
/** The text of each chip. */
export const FILTER_TEXTS = { all: "ui.activity.filter.all", active: "ui.activity.filter.active", done: "ui.activity.filter.done", failed: "ui.activity.filter.failed", versions: "ui.activity.filter.versions" };
/** The text of the state of a finished job. */
const STATE_TEXTS = { done: "ui.activity.state.done", failed: "ui.activity.state.failed", cancelled: "ui.activity.state.cancelled" };
/** The page of the project where each kind of job shows: every row opens it, whatever the state of the job. */
const PAGES = {
  ml_train: "runs",
  learn_and_suggest: "runs",
  ml_export_model: "versions",
  import_images: "data",
  export_dataset: "data",
  ml_predict: "data",
  ml_apply_model: "data",
  box_accept_likely: "data",
  mask_accept_likely: "data",
  class_accept_likely: "data",
  text_search: "data",
  ml_embed: "curation",
  curation_map: "curation",
  curation_health: "curation",
  ml_sam_encode: "label",
  ml_measure: "evaluate",
  ml_compare: "evaluate",
  export_project: "overview",
  import_project: "overview",
  example_download: "overview",
};
/** The jobs whose id names their run on the Runs tab (a learn by examples, a training). */
const RUN_KINDS = ["ml_train", "learn_and_suggest"];
/** The jobs of the application, not of a project: their rows open the components of App settings. */
const APP_KINDS = ["ml_install_extra", "ml_uninstall_extra", "ml_env_create", "ml_env_rebuild", "ml_env_delete"];

/** @type {Array<Object>} the jobs, as the API gave them (newest first) */
let jobs = [];
/** @type {Map<string, string>} the name of each project seen, so a row says the name and not the id */
const names = new Map();

/**
 * Pick the jobs that are not finished.
 * @param {Array<{state: string}>} all - the jobs of the API.
 * @returns {Array<Object>} the running ones first, then the waiting ones.
 */
function activeJobs(all) {
  return all.filter((job) => ACTIVE.includes(job.state)).sort((a, b) => ACTIVE.indexOf(b.state) - ACTIVE.indexOf(a.state));
}

/**
 * Give the kind of a job as the lists name it. Learning first prepares the images in a job of its own that carries
 * the learning it is for (`learn_type`): the row names that learning, not the preparation.
 * @param {{kind: string, params?: Object}} job - the job of the API.
 * @returns {string} the kind.
 */
function kindOf(job) {
  return job.kind === "ml_embed" && job.params?.learn_type ? "learn_and_suggest" : job.kind;
}

/**
 * Name the component a job installs or removes, as Settings > Components names it.
 * @param {{params?: Object}} job - the job of the API.
 * @returns {{name: string}} the name of the component (its id when it has no text), for the `{name}` of the kind.
 */
function componentParams(job) {
  const extra = String(job.params?.extra ?? "");
  const key = `ui.components.name.${extra}`;
  return { name: hasText(key) ? t(key) : extra };
}

/**
 * Give the name of the job as the person knows it.
 * @param {{kind: string, params?: Object}} job - the job of the API.
 * @returns {string} the translated kind ("Install of SAM 2.1" names the component), or the kind itself when it has no
 *   text.
 */
function jobName(job) {
  const kindKey = `ui.activity.kind.${kindOf(job)}`;
  const kindText = t(kindKey, componentParams(job));
  return kindText === kindKey ? kindOf(job) : kindText;
}

/**
 * Say the step the job is in, as a secondary detail of its row.
 * @param {{kind: string, params?: Object, progress?: {phase?: string|null}}} job - the job of the API.
 * @returns {string} the step ("Downloading the model weights"), or "" when the job names none, the text is unknown
 *   or it only repeats the name.
 */
function rowPhase(job) {
  const phase = job.progress?.phase;
  if (!phase || !ACTIVE.includes(job.state)) {
    return "";
  }
  const phaseKey = `ui.activity.phase.${phase}`;
  const phaseText = t(phaseKey);
  return phaseText === phaseKey || phaseText === jobName(job) ? "" : phaseText;
}

/**
 * Give the address where a job shows, so every row opens it: its run for a training, the page of the project it
 * changed (running or ended), the project an import of a project made, the components of App settings for a job of
 * the application.
 * @param {{id: string, kind: string, project: string|null, state: string, result?: Object}} job - the job of the API.
 * @returns {string|null} the address, or null for a kind with no page or a project not known.
 */
export function jobHref(job) {
  if (APP_KINDS.includes(job.kind)) {
    return "#/settings/components";
  }
  const page = PAGES[kindOf(job)];
  const project = job.project ?? job.result?.project ?? null;
  if (!project || !page) {
    return null;
  }
  if (page === "runs") {
    return modelsHref(project, page, RUN_KINDS.includes(job.kind) ? { run: job.id } : {});
  }
  if (page === "versions") {
    return modelsHref(project, page, job.params?.model != null ? { version: job.params.model } : {});
  }
  return page === "curation" ? projectHref(project, "data", null, null, { tab: "curation" }) : projectHref(project, page);
}

/**
 * Say the state of a row: the share done or Waiting for a job of the queue, the state and time of a finished one.
 * @param {Object} job - the job of the API.
 * @returns {string} the text.
 */
function stateText(job) {
  if (job.state === "queued") {
    return t("ui.activity.waiting");
  }
  if (job.state === "running") {
    return job.progress?.total > 0 ? `${Math.round((100 * job.progress.done) / job.progress.total)}%` : "";
  }
  return STATE_TEXTS[job.state] ? t(STATE_TEXTS[job.state]) : job.state;
}

/**
 * Say what a finished import did, so rows of one project do not look alike: the task, how many images it added and,
 * when there are some, how many were duplicates or refused. ("60 added", "0 added, 1 duplicate").
 * @param {Object} job - the job of the API.
 * @returns {string} the text, or "" for a job that is not a finished import.
 */
function importResult(job) {
  const counts = job.result?.counts;
  if (job.kind !== "import_images" || job.state !== "done" || !counts) {
    return "";
  }
  const parts = [t("ui.activity.result.added", { count: counts.added ?? 0 })];
  if (counts.duplicates > 0) parts.push(t("ui.activity.result.duplicates", { count: counts.duplicates }));
  if (counts.refused > 0) parts.push(t("ui.activity.result.refused", { count: counts.refused }));
  const task = job.result.task?.name;
  return `${task ? `${task}: ` : ""}${parts.join(", ")}`;
}

/**
 * Say what a finished export wrote: how many images and the folder, or the file of a whole project; and which version
 * an export of a model takes, whatever its state.
 * @param {Object} job - the job of the API.
 * @returns {string} the text, or "" for a job that is not a finished export nor an export of a model.
 */
function exportResult(job) {
  const result = job.result ?? {};
  if (job.kind === "ml_export_model") {
    return job.params?.model != null ? t("ui.activity.result.version", { model: job.params.model }) : "";
  }
  if (job.state !== "done" || !["export_dataset", "export_project"].includes(job.kind)) {
    return "";
  }
  if (job.kind === "export_project") {
    return result.file ? t("ui.activity.result.file", { file: result.file }) : "";
  }
  const folder = String(result.folder ?? "").split(/[\\/]/).filter(Boolean).at(-1) ?? "";
  return t("ui.activity.result.exported", { count: result.counts?.images ?? 0, n: formatNumber(result.counts?.images ?? 0), folder });
}

/**
 * Say how long a finished job took.
 * @param {{state: string, started?: string|null, finished?: string|null}} job - the job of the API.
 * @returns {string} for example "2 s", or "" when it did not finish or the times are unknown.
 */
function rowDuration(job) {
  if (job.state !== "done" || !job.started || !job.finished) {
    return "";
  }
  const seconds = (Date.parse(job.finished) - Date.parse(job.started)) / 1000;
  return seconds >= 0 ? formatDuration(seconds) : "";
}

/**
 * Build the row of one job.
 * @param {Object} job - the job of the API.
 * @returns {HTMLElement} the list item.
 */
export function jobRow(job) {
  const href = jobHref(job);
  const name = href ? el("a", { href, "data-activity-link": "", text: jobName(job) }) : el("span", { text: jobName(job) });
  const details = [
    rowPhase(job) ? el("span", { class: "activity-phase muted", text: rowPhase(job) }) : null,
    importResult(job) ? el("span", { class: "activity-phase", text: importResult(job) }) : null,
    exportResult(job) ? el("span", { class: "activity-phase", text: exportResult(job), title: job.result?.folder ?? null }) : null,
    rowDuration(job) ? el("span", { class: "activity-phase muted", text: rowDuration(job) }) : null,
    job.resumed > 0 && ACTIVE.includes(job.state) ? el("span", { class: "activity-phase muted", text: t("ui.activity.restarted") }) : null,
    job.finished ? el("span", { class: "activity-phase muted", text: formatDate(job.finished) }) : null,
    job.state === "failed" && job.error_code ? el("span", { class: "activity-phase activity-error", text: codeText(job.error_code, job.error_params) }) : null,
  ];
  return el(
    "li",
    { class: "activity-row", "data-job-state": job.state },
    el("span", { class: "activity-kind" }, name, ...details),
    el("span", { class: "activity-project muted", text: names.get(job.project) ?? job.project ?? "" }),
    el("span", { class: "activity-state muted", text: stateText(job) }),
  );
}

/**
 * Keep the names of the projects, so a row says the name of its project and not its id.
 * @param {Array<{id: string, name: string}>} projects - the projects of the API.
 */
export function rememberNames(projects) {
  for (const project of projects) {
    names.set(project.id, project.name);
  }
}

/**
 * Build the row of a job that is running or waiting in the panel: the row of the page, the share done as a bar and
 * Cancel.
 * @param {Object} job - the job of the API.
 * @returns {HTMLElement} the list item.
 */
export function liveRow(job) {
  const row = jobRow(job);
  const { done, total } = job.progress ?? {};
  if (job.state === "running" && total > 0) {
    row.querySelector(".activity-kind").append(el("progress", { class: "activity-bar", max: total, value: done ?? 0, "aria-label": jobName(job) }));
  }
  const asked = Boolean(job.cancel_requested);
  const text = t(asked ? "ui.activity.cancelling" : "ui.activity.cancel");
  row.append(el("button", { type: "button", class: "btn btn-ghost btn-sm activity-cancel", text, disabled: asked, onclick: () => cancelAndRefresh(job) }));
  return row;
}

/**
 * Ask the queue to cancel a job and read it again.
 * @param {{id: string}} job - the job of the API.
 * @returns {Promise<void>} resolves when the queue was read again.
 */
async function cancelAndRefresh(job) {
  await quietly(cancelJob(job.id));
  await refreshActivity();
}

/**
 * Draw the count on the button and the jobs running or waiting in the panel.
 */
function drawActivity() {
  const active = activeJobs(jobs);
  const button = document.getElementById("activity-button");
  const count = document.getElementById("activity-count");
  button.dataset.state = active.length > 0 ? "busy" : "idle";
  count.hidden = active.length === 0;
  count.textContent = String(active.length);
  button.setAttribute("title", t("ui.activity.running", { count: active.length }));
  const list = document.getElementById("activity-list");
  if (active.length === 0) {
    list.replaceChildren(el("li", { class: "menu-empty muted", text: t("ui.activity.none") }));
    return;
  }
  list.replaceChildren(...active.slice(0, MAX_ROWS).map(liveRow));
}

/**
 * Read the queue once and draw it.
 * @returns {Promise<void>} resolves when drawn (a failed read leaves what was drawn).
 */
async function refreshActivity() {
  try {
    jobs = (await api(`/api/jobs?limit=${MAX_ROWS * 2}`, { quiet: true })).jobs;
    if (jobs.some((job) => job.project && !names.has(job.project))) {
      rememberNames((await api("/api/projects", { quiet: true })).projects);
    }
  } catch (error) {
    return;
  }
  drawActivity();
}

/**
 * Draw the panel and read the queue, when the panel opens.
 */
function openActivity() {
  drawActivity();
  refreshActivity();
}

/**
 * Read the queue when the page is visible; the poll of every few seconds.
 */
function tickActivity() {
  if (document.visibilityState === "visible") {
    refreshActivity();
  }
}

/**
 * With nothing running there is nothing to list: go to the Activity page, which has the history.
 * @returns {boolean} true when the panel should open (a job is running or waiting).
 */
function openPageWhenIdle() {
  const idle = activeJobs(jobs).length === 0;
  if (idle) {
    window.location.hash = "#/activity";
  }
  return !idle;
}

/**
 * Start the button: the panel and the polling while the page is visible.
 */
export function initActivity() {
  const panel = document.getElementById("activity-panel");
  const popover = createPopover({
    wrapper: document.getElementById("activity"),
    button: document.getElementById("activity-button"),
    panel,
    onOpen: openActivity,
    canOpen: openPageWhenIdle,
  });
  window.addEventListener("hashchange", () => popover.close(false));  // a link of the panel was followed
  document.addEventListener("visibilitychange", tickActivity);
  const timer = window.setInterval(tickActivity, EVERY_MS);
  window.addEventListener("pagehide", () => window.clearInterval(timer), { once: true });
  tickActivity();
  drawActivity();
}
