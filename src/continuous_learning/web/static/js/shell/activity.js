/**
 * The activity button of the top bar: how many jobs of the queue are running or waiting, and a list of the jobs (what
 * and which step, which project, how far in that step) with the last finished, failed and cancelled ones under them,
 * each with its time, the error of a failed one and a link to what it made. Chips filter the list; the chip Versions
 * shows the history of the versions of the project open (`activity-versions.js`). Under the list, a link opens the
 * Activity page (`pages/activity.js`) with every job and pages. It asks
 * `GET /api/jobs` every few seconds while the page is visible; a failed request is ignored, the next one tries again.
 * @module shell/activity
 */

import { createPopover } from "../components/popover.js";
import { drawVersionHistory } from "./activity-versions.js";
import { api, codeText } from "./api.js";
import { el } from "./dom.js";
import { formatDate } from "./format.js";
import { t } from "./i18n.js";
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
/** The jobs whose result is a page of the project, and that page. */
const PAGES = { ml_train: "runs", learn_and_suggest: "runs", import_images: "data", export_dataset: "data", ml_predict: "data", ml_apply_model: "data", box_accept_likely: "data", mask_accept_likely: "data", ml_measure: "evaluate", ml_compare: "evaluate" };

/** @type {Array<Object>} the jobs, as the API gave them (newest first) */
let jobs = [];
/** @type {string} the chip chosen */
let filter = "all";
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
 * Give the jobs the chosen chip keeps: the running and waiting ones first, then the finished ones, newest first.
 * @returns {Array<Object>} the jobs to list.
 */
function shownJobs() {
  const finished = jobs.filter((job) => !ACTIVE.includes(job.state));
  const kept = [...activeJobs(jobs), ...finished];
  const states = FILTERS[filter];
  return states ? kept.filter((job) => states.includes(job.state)) : kept;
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
 * Give the name of the job as the person knows it.
 * @param {{kind: string, params?: Object}} job - the job of the API.
 * @returns {string} the translated kind, or the kind itself when it has no text.
 */
function jobName(job) {
  const kindKey = `ui.activity.kind.${kindOf(job)}`;
  const kindText = t(kindKey);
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
 * Give the address of what a finished job made: its run for a training, else the page of the project it changed.
 * @param {{id: string, kind: string, project: string|null, state: string}} job - the job of the API.
 * @returns {string|null} the address, or null for a job of the application or still running.
 */
export function jobHref(job) {
  const page = PAGES[kindOf(job)];
  if (!job.project || !page || ACTIVE.includes(job.state)) {
    return null;
  }
  return job.kind === "ml_train" ? modelsHref(job.project, "runs", { run: job.id }) : page === "runs" ? modelsHref(job.project, "runs") : projectHref(job.project, page);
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
 * Build the row of one job.
 * @param {Object} job - the job of the API.
 * @returns {HTMLElement} the list item.
 */
export function jobRow(job) {
  const href = jobHref(job);
  const name = href ? el("a", { href, "data-activity-link": "", text: jobName(job) }) : el("span", { text: jobName(job) });
  const details = [
    rowPhase(job) ? el("span", { class: "activity-phase muted", text: rowPhase(job) }) : null,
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
 * Choose a chip of the filter and draw the list again.
 * @param {string} name - one of the keys of `FILTERS`.
 */
function pickFilter(name) {
  filter = name;
  drawActivity();
}

/**
 * Write the chips of the filter, marking the chosen one. The chips are built once, so a refresh never takes the focus
 * away from the chip the person is on.
 */
function drawFilters() {
  const bar = document.getElementById("activity-filters");
  if (bar.childElementCount === 0) {
    bar.append(...Object.keys(FILTERS).map((name) => el("button", { type: "button", class: "chip", "data-activity-filter": name, onclick: () => pickFilter(name) })));
  }
  bar.setAttribute("aria-label", t("ui.activity.filter.label"));
  for (const chip of bar.children) {
    chip.textContent = t(FILTER_TEXTS[chip.dataset.activityFilter]);
    chip.setAttribute("aria-pressed", String(chip.dataset.activityFilter === filter));
  }
}

/**
 * Draw the count on the button, the chips and the list in the panel. The chip Versions lists the history of the
 * versions of the project open instead of the jobs; it is read when the chip is chosen or the panel opens, not at
 * every refresh of the queue.
 * @param {boolean} [fresh=true] - false for a refresh of the queue.
 */
function drawActivity(fresh = true) {
  const running = activeJobs(jobs).length;
  const button = document.getElementById("activity-button");
  const count = document.getElementById("activity-count");
  button.dataset.state = running > 0 ? "busy" : "idle";
  count.hidden = running === 0;
  count.textContent = String(running);
  button.setAttribute("title", t("ui.activity.running", { count: running }));
  drawFilters();
  const list = document.getElementById("activity-list");
  list.dataset.showing = filter;
  if (filter === "versions") {
    if (fresh) {
      drawVersionHistory(list);
    }
    return;
  }
  const shown = shownJobs();
  if (shown.length === 0) {
    list.replaceChildren(el("li", { class: "menu-empty muted", text: t(filter === "all" ? "ui.activity.none" : "ui.activity.none_here") }));
    return;
  }
  list.replaceChildren(...shown.slice(0, MAX_ROWS).map(jobRow));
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
  drawActivity(false);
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
 * Start the button: the panel and the polling while the page is visible.
 */
export function initActivity() {
  const panel = document.getElementById("activity-panel");
  panel.querySelector(".activity-list").before(el("div", { class: "activity-filters", id: "activity-filters", role: "group" }));
  const popover = createPopover({
    wrapper: document.getElementById("activity"),
    button: document.getElementById("activity-button"),
    panel,
    onOpen: openActivity,
  });
  window.addEventListener("hashchange", () => popover.close(false));  // a link of the panel was followed
  document.addEventListener("visibilitychange", tickActivity);
  const timer = window.setInterval(tickActivity, EVERY_MS);
  window.addEventListener("pagehide", () => window.clearInterval(timer), { once: true });
  tickActivity();
  drawActivity();
}
