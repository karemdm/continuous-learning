/**
 * The activity button of the top bar: how many jobs of the queue are running or waiting (the badge) and, in a small
 * panel under it that opens on any screen, up to 5 of those jobs (what and which step, which project, how far, the time
 * left, with Cancel), the last 3 that ended (done, failed or cancelled, each linking to where its result shows, with
 * Resume when a cancelled or interrupted one can go on from where it stopped) and a
 * link to the Activity page (`pages/activity.js`), where the history, the filters and the versions live. While the
 * panel is open the queue is read every few seconds; closed, only the count is, more slowly. A failed request is
 * ignored, the next one tries again.
 * @module shell/activity
 */

import { pathLine } from "../components/path-line.js";
import { createPopover } from "../components/popover.js";
import { api, codeText, quietly } from "./api.js";
import { el } from "./dom.js";
import { formatDate, formatDuration, formatNumber } from "./format.js";
import { hasText, t } from "./i18n.js";
import { icon } from "./icons.js";
import { cancelJob, resumeJob } from "./poll.js";
import { modelsHref, projectHref } from "./routes.js";

const EVERY_MS = 3000;
/** While the panel is closed only the badge needs the queue: one read every this many ticks. */
const CLOSED_TICKS = 5;
/** How many running or waiting jobs the panel lists, and how many ended ones. */
const MAX_LIVE = 5;
const MAX_ENDED = 3;
/** The states of a job that is not finished. */
export const ACTIVE = ["queued", "running"];
/** The chips of the list and the states each one keeps. */
export const FILTERS = { all: null, active: ACTIVE, done: ["done"], failed: ["failed", "cancelled"], versions: [] };
/** The text of each chip. */
export const FILTER_TEXTS = { all: "ui.activity.filter.all", active: "ui.activity.filter.active", done: "ui.activity.filter.done", failed: "ui.activity.filter.failed", versions: "ui.activity.filter.versions" };
/** The word, the tone and the icon of the badge of each state of a job (Activity and Models > Runs). */
const STATE_TEXT = { queued: "ui.models.state.queued", running: "ui.models.state.running", done: "ui.models.state.done", cancelled: "ui.models.state.cancelled", failed: "ui.models.state.failed" };
const STATE_TONE = { queued: "", running: "badge-info", done: "badge-ok", cancelled: "badge-warn", failed: "badge-danger" };
const STATE_ICON = { queued: "hourglass", running: "sparkle", done: "check", cancelled: "stop", failed: "warning" };

/**
 * Make the badge of a state (an icon and a word, never colour alone).
 * @param {string} state - `queued`, `running`, `done`, `cancelled` or `failed`.
 * @param {string} [text] - the words of the badge (default: the name of the state).
 * @returns {HTMLElement} the badge.
 */
export function stateBadge(state, text = t(STATE_TEXT[state] ?? "ui.models.state.done")) {
  return el("span", { class: `badge ${STATE_TONE[state] ?? ""}` }, icon(STATE_ICON[state] ?? "check"), el("span", { text }));
}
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
  curation_label_check: "curation",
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

/** @type {Array<Object>} the jobs running or waiting, as the API gave them */
let active = [];
/** @type {Array<Object>} the last jobs that ended (done, failed or cancelled), newest first */
let ended = [];
/** @type {{isOpen: Function}|null} the panel */
let popover = null;
let ticks = 0;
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

/** The families that learn by examples and train nothing (they match, or derive from another version). */
const BY_EXAMPLE = /-(matching|derived)-/;

/**
 * Give the kind of a job as the person started it. A job that is a step of a bigger action (learning first reads the
 * images in a job of its own, a suggestion may too) carries that action in `step_of`: its row is named and opens the
 * page as the action.
 * @param {{kind: string, params?: Object}} job - the job of the API.
 * @returns {string} the kind.
 */
function kindOf(job) {
  return job.params?.step_of ?? job.kind;
}

/**
 * Give the kind of a job as its name is worded: a step is named as its action, and learning by examples (a family that
 * trains nothing) is not called training.
 * @param {{kind: string, params?: Object}} job - the job of the API.
 * @returns {string} the kind.
 */
function nameKindOf(job) {
  return job.kind === "ml_train" && BY_EXAMPLE.test(String(job.params?.family ?? "")) ? "learn_by_example" : kindOf(job);
}

/**
 * Give the values the name of a job is worded with: the component a job installs or removes, as Settings >
 * Components names it, and the two versions a comparison weighs.
 * @param {{params?: Object}} job - the job of the API.
 * @returns {{name: string, a?: number, b?: number}} the name of the component (its id when it has no text), for the
 *   `{name}` of the kind, and the versions of a comparison for `m{b}` and `m{a}`.
 */
function nameParams(job) {
  const extra = String(job.params?.extra ?? "");
  const key = `ui.components.name.${extra}`;
  return { name: hasText(key) ? t(key) : extra, a: job.params?.a, b: job.params?.b, model: job.params?.model };
}

/**
 * Give the name of the job as the person knows it: in the present while it waits or runs, in the past only once it is
 * done; a failed or cancelled job keeps the name of the action, so it never claims it happened.
 * @param {{kind: string, state?: string, params?: Object}} job - the job of the API.
 * @returns {string} the translated kind ("Installing SAM 2.1" names the component), or the kind itself when it has no
 *   text.
 */
function jobName(job) {
  const ended = job.state === "done" && hasText(`ui.activity.kind.${nameKindOf(job)}.ended`);
  const kindKey = `ui.activity.kind.${nameKindOf(job)}${ended ? ".ended" : ""}`;
  const kindText = t(kindKey, nameParams(job));
  return kindText === kindKey ? nameKindOf(job) : kindText;
}

/**
 * Say the step the job is in, as a secondary detail of its row.
 * @param {{kind: string, params?: Object, progress?: {phase?: string|null}}} job - the job of the API.
 * @returns {string} the step ("Downloading the model weights"; a job that is a step of a bigger action says what it
 *   does, "Embedding the images", before it names a phase), or "" when the job names none, the text is unknown or it
 *   only repeats the name.
 */
function rowPhase(job) {
  const phase = job.progress?.phase;
  if (!ACTIVE.includes(job.state)) {
    return "";
  }
  const phaseKey = phase ? `ui.activity.phase.${phase}` : `ui.activity.kind.${job.kind}`;
  const phaseText = phase || job.params?.step_of ? t(phaseKey) : phaseKey;
  return phaseText === phaseKey || phaseText === jobName(job) ? "" : phaseText;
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
  return page === "curation" ? projectHref(project, "data", null, null, { tab: "curation" }) : projectHref(project, page);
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
  return el("span", { class: "activity-state" }, stateBadge(job.state, text));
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
 * Give the whole folder a finished job wrote to, to read and copy.
 * @param {Object} job - the job of the API.
 * @returns {string} the path, or "" for a job that is not done or wrote no folder.
 */
function writtenFolder(job) {
  return job.state === "done" && typeof job.result?.folder === "string" ? job.result.folder : "";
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
 * @param {{state: string, resumed?: number, progress?: {total?: number, kept?: number}}} job - the job of the API.
 * @returns {string} the note, or "" for a job that never started again or that ended.
 */
function restartedNote(job) {
  if (!(job.resumed > 0) || !ACTIVE.includes(job.state)) {
    return "";
  }
  const kept = job.progress?.kept ?? 0;
  return kept > 0 ? t("ui.activity.resumed", { done: formatNumber(kept), total: formatNumber(job.progress.total ?? 0) }) : t("ui.activity.restarted");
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
  return el(
    "li",
    { class: "activity-row", "data-job-state": job.state },
    el("span", { class: "activity-kind" }, name, ...details),
    el("span", { class: "activity-project muted", text: names.get(projectOf(job)) ?? projectOf(job) ?? "" }),
    stateCell(job),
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
 * Say the time left of a running job, when the queue could estimate it.
 * @param {{state: string, eta_seconds?: number|null}} job - the job of the API.
 * @returns {string} for example "up to about 2 min left", or "" while there is no estimate.
 */
function timeLeft(job) {
  return job.state === "running" && typeof job.eta_seconds === "number" ? t("ui.models.run.left", { time: formatDuration(job.eta_seconds) }) : "";
}

/**
 * Build the row of a job that is running or waiting, in the panel and on the Activity page: the row of the page,
 * the share done as a bar, the time left and Cancel.
 * @param {Object} job - the job of the API.
 * @param {Function} [afterCancel] - called once the queue was read again after Cancel (the page draws its list again).
 * @returns {HTMLElement} the list item.
 */
export function liveRow(job, afterCancel = () => undefined) {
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
  const text = t(asked ? "ui.activity.cancelling" : "ui.activity.cancel");
  row.append(el("button", { type: "button", class: "btn btn-secondary btn-sm activity-cancel", text, disabled: asked, onclick: () => cancelAndRefresh(job, afterCancel) }));
  return row;
}

/**
 * Ask the queue to cancel a job and read it again.
 * @param {{id: string}} job - the job of the API.
 * @param {Function} afterCancel - called when the queue was read again.
 * @returns {Promise<void>} resolves when the queue was read again.
 */
async function cancelAndRefresh(job, afterCancel) {
  await quietly(cancelJob(job.id));
  await refreshActivity();
  afterCancel();
}

/**
 * Build the row of a job that ended, in the panel and on the Activity page: the row of the page and, for a cancelled or
 * interrupted job that kept what it had done, Resume, which puts it back in the queue to go on from where it stopped.
 * @param {Object} job - the job of the API.
 * @param {Function} [afterResume] - called once the queue was read again after Resume (the page draws its list again).
 * @returns {HTMLElement} the list item.
 */
export function endedRow(job, afterResume = () => undefined) {
  const row = jobRow(job);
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
 * Read the queue and draw it: the jobs running or waiting and, with the panel open, the last ones that ended.
 * @param {boolean} [withEnded] - read the ended ones too (default: when the panel is open).
 * @returns {Promise<void>} resolves when drawn (a failed read leaves what was drawn).
 */
async function refreshActivity(withEnded = Boolean(popover?.isOpen())) {
  try {
    const live = (await api("/api/jobs?state=queued&state=running", { quiet: true })).jobs;
    const last = withEnded ? (await api(`/api/jobs?state=done&state=failed&state=cancelled&limit=${MAX_ENDED}&actions=true`, { quiet: true })).jobs : ended;
    if ([...live, ...last].some((job) => projectOf(job) && !names.has(projectOf(job)))) {
      rememberNames((await api("/api/projects", { quiet: true })).projects);
    }
    active = activeJobs(live);
    ended = last;
  } catch (error) {
    return;
  }
  drawActivity();
  document.dispatchEvent(new CustomEvent("cl:queue"));  // a screen that shows what jobs make reads it again (Models)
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
