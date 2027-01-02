/**
 * The activity button of the top bar: how many jobs of the queue are running or waiting (the badge) and, in a small
 * panel under it that opens on any screen, up to 5 of those jobs (what and which step, which project, how far, the time
 * left, with Pause), the last 3 that ended (done, failed, paused or canceled, each linking to where its result shows,
 * with Resume when a paused or interrupted one can go on from what it kept) and a
 * link to the Activity page (`pages/activity.js`), where the history, the filters and the versions live. While the
 * panel is open the queue is read every few seconds; closed, only the count is, more slowly. A failed request is
 * ignored, the next one tries again.
 * @module shell/activity
 */

import { pathLine } from "../components/path-line.js";
import { createPopover } from "../components/popover.js";
import { api, codeText, quietly } from "./api.js";
import { askDialog } from "./dialog.js";
import { el } from "./dom.js";
import { formatDate, formatDuration, formatNumber } from "./format.js";
import { t } from "./i18n.js";
import { icon } from "./icons.js";
import { jobName, jobStep, kindOf, labelsOnKnownImages } from "./job-names.js";
import { cancelJob, resumeJob } from "./poll.js";
import { modelsHref, projectHref } from "./routes.js";

const EVERY_MS = 3000;
/** While the panel is closed only the badge needs the queue: one read every this many ticks. */
const CLOSED_TICKS = 5;
/** How many running or waiting jobs the panel lists, and how many ended ones. */
const MAX_LIVE = 5;
const MAX_ENDED = 3;
/** The jobs that ended, newest first (add `limit`). */
const ENDED_JOBS = "/api/jobs?state=done&state=failed&state=cancelled&hide_internal=true";
/** The states of a job that is not finished. */
export const ACTIVE = ["queued", "running"];
/** The chips of the list and the states each one keeps. */
export const FILTERS = { all: null, active: ACTIVE, done: ["done"], failed: ["failed", "cancelled"], versions: [] };
/** The text of each chip. */
export const FILTER_TEXTS = { all: "ui.activity.filter.all", active: "ui.activity.filter.active", done: "ui.activity.filter.done", failed: "ui.activity.filter.failed", versions: "ui.activity.filter.versions" };
/** The word, the tone and the icon of the badge of each state of a job (Activity and Models > Runs). */
const STATE_TEXT = { queued: "ui.models.state.queued", running: "ui.models.state.running", done: "ui.models.state.done", paused: "ui.models.state.paused", cancelled: "ui.models.state.cancelled", failed: "ui.models.state.failed" };
const STATE_TONE = { queued: "", running: "badge-info", done: "badge-ok", paused: "badge-warn", cancelled: "badge-warn", failed: "badge-danger" };
const STATE_ICON = { queued: "hourglass", running: "sparkle", done: "check", paused: "pause", cancelled: "stop", failed: "warning" };

/**
 * Give the state a job or a run shows: Paused for one that kept its work and can go on (`resumable`: paused, or
 * interrupted when the app closed), as Resume is offered.
 * @param {{state: string, resumable?: boolean}} job - the job of the API, or a run.
 * @returns {string} `paused`, or the state of the API.
 */
export function shownState(job) {
  return job.resumable === true ? "paused" : job.state;
}

/**
 * Pause a job: a running job that cannot go on from where it stops asks first, since running it again starts from
 * the beginning; the others pause at once (a waiting one has done nothing yet).
 * @param {{id: string, state: string, pausable?: boolean}} job - the job of the API.
 * @returns {Promise<boolean>} true once the pause was asked, false when the person kept the job running.
 */
export async function pauseJob(job) {
  if (job.state === "running" && job.pausable === false) {
    const name = jobName(job);
    const body = el("p", { text: t("ui.activity.pause_restarts", { name }) });
    const agreed = await askDialog({ title: t("ui.activity.pause_title", { name }), body, action: { label: t("ui.activity.pause"), kind: "danger" } });
    if (!agreed) {
      return false;
    }
  }
  await quietly(cancelJob(job.id));
  return true;
}

/**
 * Make the badge of a state (an icon and a word, never colour alone).
 * @param {string} state - `queued`, `running`, `done`, `cancelled` or `failed`.
 * @param {string} [text] - the words of the badge (default: the name of the state).
 * @returns {HTMLElement} the badge.
 */
export function stateBadge(state, text = t(STATE_TEXT[state] ?? "ui.models.state.done")) {
  return el("span", { class: `badge ${STATE_TONE[state] ?? ""}` }, icon(STATE_ICON[state] ?? "check"), el("span", { text }));
}
/** The tabs of Data a job can open (`?tab=`): the embeddings and the map show on Map, the checks on Curation. */
const DATA_TABS = ["curation", "map"];
/** The page of the project where each kind of job shows: every row opens it, whatever the state of the job. */
const PAGES = {
  ml_train: "runs",
  learn_and_suggest: "runs",
  ml_export_model: "versions",
  import_images: "data",
  import_tracks: "data",
  export_dataset: "data",
  ml_predict: "data",
  ml_apply_model: "data",
  box_accept_likely: "data",
  mask_accept_likely: "data",
  class_accept_likely: "data",
  text_search: "data",
  text_prompt: "data",
  ml_embed: "map",
  curation_map: "map",
  curation_health: "curation",
  curation_label_check: "curation",
  ml_sam_encode: "label",
  ml_video_propagate: "label",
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

/** @type {Array<Object>} the jobs running or waiting, as the API gave them */
let active = [];
/** @type {Array<Object>} the last jobs that ended (done, failed or cancelled), newest first */
let ended = [];
/** @type {{isOpen: Function}|null} the panel */
let popover = null;
let ticks = 0;
/** @type {string|null} the jobs running or waiting at the last read, with their state and progress (`queueStamp`), and the newest that ended */
let stamp = null;
/** @type {Map<string, string>} the name of each project seen, so a row says the name and not the id */
const names = new Map();
/** @type {Map<string, string>} the name of each project that is in the Trash (it is not in the list any more) */
const trashed = new Map();
/** @type {Set<string>} the ids the Trash was already read for, so a deleted project is looked up once */
const looked = new Set();

/**
 * Pick the jobs that are not finished.
 * @param {Array<{state: string}>} all - the jobs of the API.
 * @returns {Array<Object>} the running ones first, then the waiting ones.
 */
function activeJobs(all) {
  return all.filter((job) => ACTIVE.includes(job.state)).sort((a, b) => ACTIVE.indexOf(b.state) - ACTIVE.indexOf(a.state));
}

/**
 * Tell which project a job is about: its own, or the one an import of a project made once done.
 * @param {{project: string|null, result?: Object}} job - the job of the API.
 * @returns {string|null} the project id, or null for a job that belongs to no project.
 */
export function projectOf(job) {
  return job.project ?? job.result?.project ?? null;
}

/**
 * Give the address where a job shows, so every row opens it: its run for a training, the page of the project it
 * changed (running or ended; the embeddings and the map open the Map tab of Data, the checks its Curation tab), the
 * project an import of a project made, the components of App settings for a job of the application.
 * @param {{id: string, kind: string, project: string|null, state: string, result?: Object}} job - the job of the API.
 * @returns {string|null} the address, or null for a kind with no page or a project not known.
 */
export function jobHref(job) {
  if (APP_KINDS.includes(job.kind)) {
    return "#/settings/components";
  }
  const page = PAGES[kindOf(job)];
  const project = projectOf(job);
  if (!project || !page) {
    return null;
  }
  if (page === "runs") {
    return modelsHref(project, page, RUN_KINDS.includes(job.kind) ? { run: job.id } : {});
  }
  if (page === "versions") {
    return modelsHref(project, page, job.params?.model != null ? { version: job.params.model } : {});
  }
  return DATA_TABS.includes(page) ? projectHref(project, "data", null, null, { tab: page }) : projectHref(project, page);
}

/**
 * Say the state of a row as a badge, as Models > Runs shows it: Waiting for a job of the queue, Running and the share
 * done for a running one ("Running · 16%"), the outcome of a finished one.
 * @param {Object} job - the job of the API.
 * @returns {HTMLElement} the cell.
 */
function stateCell(job) {
  const share = job.state === "running" && job.progress?.total > 0 ? Math.round((100 * job.progress.done) / job.progress.total) : null;
  const text = job.state === "queued" ? t("ui.activity.waiting") : share !== null ? `${t(STATE_TEXT.running)} · ${share}%` : undefined;
  return el("span", { class: "activity-state" }, stateBadge(shownState(job), text));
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
  const parts = [];
  if (labelsOnKnownImages(counts, job.result.labels)) {
    parts.push(t("ui.activity.result.labels_on_known", { count: job.result.labels.set }));  // not "0 added, 40 duplicates"
  } else {
    parts.push(t("ui.activity.result.added", { count: counts.added ?? 0 }));
    if (counts.duplicates > 0) parts.push(t("ui.activity.result.duplicates", { count: counts.duplicates }));
  }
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
 * Give the whole folder a finished job wrote to, to read and copy.
 * @param {Object} job - the job of the API.
 * @returns {string} the path, or "" for a job that is not done or wrote no folder; a project archive keeps its
 *   folder in its parameters.
 */
function writtenFolder(job) {
  const folder = job.kind === "export_project" ? job.params?.folder : job.result?.folder;
  return job.state === "done" && typeof folder === "string" ? folder : "";
}

/**
 * Name the folder a dataset export that waits or runs writes to, so the rows of one kind can be told apart.
 * @param {Object} job - the job of the API.
 * @returns {string} for example "To flowers-coco", or "" for a job of another kind or one that ended.
 */
function exportTarget(job) {
  const folder = String(job.params?.folder ?? "").split(/[\\/]/).filter(Boolean).at(-1) ?? "";
  return job.kind === "export_dataset" && ACTIVE.includes(job.state) && folder !== "" ? t("ui.activity.export_to", { folder }) : "";
}

/**
 * Say which version a finished learning or training made.
 * @param {Object} job - the job of the API.
 * @returns {string} for example "Version m3", or "" for a job of another kind, one that is not done or one that
 *   was stopped before it made a version.
 */
function versionMade(job) {
  const number = job.result?.model;
  if (!RUN_KINDS.includes(job.kind) || job.state !== "done" || job.result?.cancelled || !Number.isInteger(number)) {
    return "";
  }
  return t("ui.activity.result.version", { model: number });
}

/**
 * Say how long a finished job took.
 * @param {{state: string, started?: string|null, finished?: string|null, earlier_seconds?: number}} job - the job of
 *   the API.
 * @returns {string} for example "2 s", also for a job that was cancelled or failed, or "" while it waits or runs or
 *   when the times are unknown; the seconds the attempts before the last one and the steps before it ran
 *   (`earlier_seconds`) are added.
 */
function rowDuration(job) {
  if (ACTIVE.includes(job.state) || !job.started || !job.finished) {
    return "";
  }
  const seconds = (Date.parse(job.finished) - Date.parse(job.started)) / 1000 + (job.earlier_seconds ?? 0);
  return seconds >= 0 ? formatDuration(seconds) : "";
}

/**
 * Say that the app was restarted while a job ran and the job started again, or, in a step that kept what its earlier
 * attempt did, that it resumed and how much was already done; only while it waits or runs: once it ended the time it
 * took already adds up its attempts, and the note would read as the outcome.
 * @param {{kind: string, state: string, resumed?: number, params?: {kept_epochs?: number, run_epochs?: number},
 *   progress?: {total?: number, kept?: number}}} job - the job of the API.
 * @returns {string} the note, or "" for a job that never started again or that ended.
 */
function restartedNote(job) {
  if (!(job.resumed > 0) || !ACTIVE.includes(job.state)) {
    return "";
  }
  const kept = job.progress?.kept ?? 0;
  if (kept <= 0) {
    return t("ui.activity.restarted");
  }
  const { kept_epochs: done, run_epochs: epochs } = job.params ?? {};  // a training tells its own epochs, as Runs does
  if (job.kind === "ml_train" && epochs > 0 && done >= 0) {
    return t("ui.activity.resumed_epochs", { done: formatNumber(done), total: formatNumber(epochs) });
  }
  const total = job.progress.total ?? 0;
  return t("ui.activity.resumed", { done: formatNumber(kept), total: formatNumber(total) });
}

/**
 * Build the row of one job: the name, then under it the project and the details, then the state.
 * @param {Object} job - the job of the API.
 * @returns {HTMLElement} the list item.
 */
export function jobRow(job) {
  const href = jobHref(job);
  const name = href ? el("a", { href, "data-activity-link": "", text: jobName(job) }) : el("span", { text: jobName(job) });
  const details = [
    jobStep(job) ? el("span", { class: "activity-phase muted", text: jobStep(job) }) : null,
    importResult(job) ? el("span", { class: "activity-phase", text: importResult(job) }) : null,
    exportResult(job) ? el("span", { class: "activity-phase", text: exportResult(job) }) : null,
    writtenFolder(job) ? el("span", { class: "activity-phase" }, pathLine(writtenFolder(job))) : null,
    exportTarget(job) ? el("span", { class: "activity-phase", text: exportTarget(job) }) : null,
    versionMade(job) ? el("span", { class: "activity-phase", text: versionMade(job) }) : null,
    rowDuration(job) ? el("span", { class: "activity-phase muted", text: rowDuration(job) }) : null,
    restartedNote(job) ? el("span", { class: "activity-phase muted", text: restartedNote(job) }) : null,
    job.params?.by_app ? el("span", { class: "activity-phase muted", text: t("ui.activity.by_app") }) : null,
    job.finished ? el("span", { class: "activity-phase muted", text: formatDate(job.finished) }) : null,
    job.state === "failed" && job.error_code ? el("span", { class: "activity-phase activity-error", text: codeText(job.error_code, job.error_params) }) : null,
  ];
  const project = el("span", { class: "activity-project muted", text: projectLabel(job) });
  return el(
    "li",
    { class: "activity-row", "data-job-state": job.state },
    el("span", { class: "activity-kind" }, name, project, ...details),
    stateCell(job),
  );
}

/**
 * Say the project of a job by its name: the list's, the Trash's or the one the job recorded; never the bare id.
 * @param {{project: string|null, result?: Object}} job - the job of the API.
 * @returns {string} the name, marked when the project is in the Trash, or "" for a job of no project.
 */
function projectLabel(job) {
  const id = projectOf(job);
  if (!id) {
    return "";
  }
  if (names.has(id)) {
    return names.get(id);
  }
  const name = trashed.get(id) ?? job.result?.name;
  if (!name) {
    return t("ui.activity.project_gone");
  }
  return trashed.has(id) ? t("ui.activity.in_trash", { name }) : name;
}

/**
 * Read the names of the projects that are in the Trash, for the ids the list does not know (once per id).
 * @param {string[]} ids - the project ids of jobs.
 * @returns {Promise<void>} resolves when the names are kept (a failed read leaves them).
 */
export async function readTrashedNames(ids) {
  const missing = ids.filter((id) => id && !names.has(id) && !looked.has(id));
  if (missing.length === 0) {
    return;
  }
  missing.forEach((id) => looked.add(id));
  for (const copy of (await api("/api/trash", { quiet: true })).projects) {
    trashed.set(copy.project_id, copy.name);
  }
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
 * Say the time left of a running job, when the queue could estimate it.
 * @param {{state: string, eta_seconds?: number|null}} job - the job of the API.
 * @returns {string} for example "up to about 2 min left", or "" while there is no estimate.
 */
function timeLeft(job) {
  return job.state === "running" && typeof job.eta_seconds === "number" ? t("ui.models.run.left", { time: formatDuration(job.eta_seconds) }) : "";
}

/**
 * Build the row of a job that is running or waiting, in the panel and on the Activity page: the row of the page,
 * the share done as a bar, the time left and Pause.
 * @param {Object} job - the job of the API.
 * @param {Function} [afterPause] - called once the queue was read again after Pause (the page draws its list again).
 * @returns {HTMLElement} the list item.
 */
export function liveRow(job, afterPause = () => undefined) {
  const row = jobRow(job);
  const { done, total } = job.progress ?? {};
  const left = timeLeft(job);
  if (left) {
    row.querySelector(".activity-kind").append(el("span", { class: "activity-phase muted", text: left }));
  }
  if (job.state === "running" && total > 0) {
    row.querySelector(".activity-kind").append(el("progress", { class: "activity-bar", max: total, value: done ?? 0, "aria-label": jobName(job) }));
  }
  const asked = Boolean(job.cancel_requested);
  const text = t(asked ? "ui.activity.pausing" : "ui.activity.pause");
  const help = job.state === "running" && job.progress?.unit === "batches" ? t("ui.activity.pause_epochs") : undefined;  // the epoch under way is not kept
  row.append(el("button", { type: "button", class: "btn btn-secondary btn-sm activity-cancel", disabled: asked, title: help, onclick: () => pauseAndRefresh(job, afterPause) }, icon("pause"), el("span", { text })));
  return row;
}

/**
 * Pause a job (`pauseJob`) and read the queue again.
 * @param {Object} job - the job of the API.
 * @param {Function} afterPause - called when the queue was read again.
 * @returns {Promise<void>} resolves when the queue was read again, or at once when the person kept the job running.
 */
async function pauseAndRefresh(job, afterPause) {
  if (await pauseJob(job)) {
    await refreshActivity();
    afterPause();
  }
}

/**
 * Build the row of a job that ended, in the panel and on the Activity page: the row of the page and, for a paused or
 * interrupted job that kept what it had done, what it kept and Resume, which puts it back in the queue to go on from
 * what it kept (a training, from its last complete epoch).
 * @param {Object} job - the job of the API.
 * @param {Function} [afterResume] - called once the queue was read again after Resume (the page draws its list again).
 * @returns {HTMLElement} the list item.
 */
export function endedRow(job, afterResume = () => undefined) {
  const row = jobRow(job);
  const { done = 0, total, unit } = job.progress ?? {};
  const epochs = unit === "epochs";  // a training keeps its complete epochs: Resume starts the next one, even from none
  if (job.resumable && total > 0 && (done > 0 || epochs)) {
    const key = epochs ? "ui.activity.kept_epochs" : "ui.activity.kept";
    const next = formatNumber(Math.min(done + 1, total));
    row.querySelector(".activity-kind").append(el("span", { class: "activity-phase muted", text: t(key, { done: formatNumber(done), total: formatNumber(total), next }) }));
  }
  if (job.resumable) {
    row.append(el("button", { type: "button", class: "btn btn-secondary btn-sm activity-resume", text: t("ui.activity.resume"), onclick: () => resumeAndRefresh(job, afterResume) }));
  }
  return row;
}

/**
 * Ask the queue to resume a job and read it again; a refusal (the same work already runs...) shows as a toast.
 * @param {{id: string}} job - the job of the API.
 * @param {Function} afterResume - called when the queue was read again.
 * @returns {Promise<void>} resolves when the queue was read again.
 */
async function resumeAndRefresh(job, afterResume) {
  await resumeJob(job.id).catch(() => null);
  await refreshActivity(true);
  afterResume();
}

/**
 * Make the controls of a row of the panel reachable with the arrow keys, and mark the row by its job.
 * @param {HTMLElement} row - the list item.
 * @param {{id: string}} job - the job of the API.
 * @param {boolean} [isEnded] - the row of a job that ended (its date and time taken stay on the Activity page).
 * @returns {HTMLElement} the row.
 */
function reachable(row, job, isEnded = false) {
  row.dataset.jobId = job.id;
  row.classList.toggle("is-ended", isEnded);
  row.querySelectorAll("a, button").forEach((control) => control.classList.add("popover-item"));
  return row;
}

/**
 * Build the sub-heading of a group of rows of the panel.
 * @param {string} key - the text of the heading.
 * @returns {HTMLElement} the list item.
 */
function groupHeading(key) {
  return el("li", { class: "menu-group", role: "presentation", text: t(key) });
}

/**
 * Build the items of the panel: the jobs running or waiting (or that nothing is), then the last ones that ended.
 * @returns {HTMLElement[]} the list items.
 */
function panelItems() {
  const live = active.slice(0, MAX_LIVE).map((job) => reachable(liveRow(job), job));
  const items = [groupHeading("ui.activity.panel.active"), ...(live.length > 0 ? live : [el("li", { class: "menu-empty muted", text: t("ui.activity.none") })])];
  if (ended.length > 0) {
    items.push(groupHeading("ui.activity.panel.ended"), ...ended.slice(0, MAX_ENDED).map((job) => reachable(endedRow(job), job, true)));
  }
  return items;
}

/**
 * Draw the count on the button and the jobs in the panel, keeping the keyboard focus on the same control of the
 * same job when the list is drawn again.
 */
function drawActivity() {
  const button = document.getElementById("activity-button");
  const count = document.getElementById("activity-count");
  button.dataset.state = active.length > 0 ? "busy" : "idle";
  count.hidden = active.length === 0;
  count.textContent = String(active.length);
  button.removeAttribute("title");
  if (!popover?.isOpen()) {  // the tooltip would hang over the open panel
    button.setAttribute("title", t("ui.activity.running", { count: active.length }));
  }
  const list = document.getElementById("activity-list");
  const focused = list.contains(document.activeElement) ? document.activeElement : null;
  const place = focused ? [focused.closest("[data-job-id]")?.dataset.jobId, focused.tagName] : null;
  list.replaceChildren(...panelItems());
  if (place) {  // the same control of the same job, or the first of the panel when that job is gone from the list
    const kept = [...list.querySelectorAll("[data-job-id]")].find((row) => row.dataset.jobId === place[0])?.querySelector(place[1].toLowerCase());
    (kept ?? document.getElementById("activity-panel").querySelector(".popover-item"))?.focus();
  }
}

/**
 * Sum up the jobs running or waiting: it changes when one starts, moves on or ends.
 * @param {Array<Object>} live - the jobs running or waiting, as the API gave them.
 * @returns {string} their ids, states and progress, in the order of their ids.
 */
export function queueStamp(live) {
  return live.map((job) => `${job.id}:${job.state}:${JSON.stringify(job.progress ?? null)}`).sort().join("|");
}

/**
 * Sum up the jobs that ended: how many there are and the newest, so a job that started and ended between two reads of
 * the queue still changes it (the newest one is enough to see it, and one tiny read gives it while the panel is closed).
 * @param {{jobs: Array<{id: string, state: string}>, total: number}} answer - the jobs that ended, newest first.
 * @returns {string} their count and the id and state of the newest.
 */
function endedMark(answer) {
  const newest = answer.jobs[0];
  return `${answer.total}:${newest ? `${newest.id}:${newest.state}` : ""}`;
}

/**
 * Read the queue and draw it: the jobs running or waiting and, with the panel open, the last ones that ended.
 * @param {boolean} [withEnded] - read the ended ones too (default: when the panel is open).
 * @returns {Promise<void>} resolves when drawn (a failed read leaves what was drawn).
 */
async function refreshActivity(withEnded = Boolean(popover?.isOpen())) {
  let finished;
  try {
    const live = (await api("/api/jobs?state=queued&state=running&hide_internal=true", { quiet: true })).jobs;
    finished = await api(`${ENDED_JOBS}&limit=${withEnded ? MAX_ENDED : 1}${withEnded ? "&actions=true" : ""}`, { quiet: true });
    const last = withEnded ? finished.jobs : ended;
    if ([...live, ...last].some((job) => projectOf(job) && !names.has(projectOf(job)))) {
      rememberNames((await api("/api/projects", { quiet: true })).projects);
      await readTrashedNames([...live, ...last].map(projectOf));
    }
    active = activeJobs(live);
    ended = last;
  } catch (error) {
    return;
  }
  drawActivity();
  const seen = stamp;
  stamp = `${queueStamp(active)}#${endedMark(finished)}`;  // a job that started and ended between two reads shows here
  if (seen !== null && seen !== stamp) {  // a screen that shows what jobs make reads it again (Models)
    document.dispatchEvent(new CustomEvent("cl:queue"));
  }
}

/**
 * Draw the panel and read the queue, when the panel opens.
 */
function openActivity() {
  drawActivity();
  document.getElementById("activity-button").removeAttribute("title");
  refreshActivity(true);  // the panel is not shown yet when it calls this
}

/**
 * Read the queue when the page is visible: every few seconds with the panel open, and for the badge alone every
 * few ticks while it is closed.
 */
function tickActivity() {
  ticks += 1;
  if (document.visibilityState === "visible" && (popover?.isOpen() || ticks % CLOSED_TICKS === 0)) {
    refreshActivity();
  }
}

/**
 * Start the button: the panel, and the polling of the queue while the page is visible.
 */
export function initActivity() {
  const panel = document.getElementById("activity-panel");
  popover = createPopover({
    wrapper: document.getElementById("activity"),
    button: document.getElementById("activity-button"),
    panel,
    onOpen: openActivity,
    onClose: drawActivity,
  });
  window.addEventListener("hashchange", () => popover.close(false));  // a link of the panel was followed
  document.addEventListener("cl:language", drawActivity);  // the texts of the button and the rows follow the language
  document.addEventListener("visibilitychange", () => document.visibilityState === "visible" && refreshActivity());
  const timer = window.setInterval(tickActivity, EVERY_MS);
  window.addEventListener("pagehide", () => window.clearInterval(timer), { once: true });
  refreshActivity();
}
