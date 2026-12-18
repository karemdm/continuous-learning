/**
 * The embed job as Curation starts it: the empty state of the map with its button, the sentence of a check that needs
 * the embeddings, the consent step when the weights are not downloaded yet, and the wait for the job, after which the
 * screen reads its findings again.
 * @module components/curation/curation-embed
 */

import { ApiError, api, codeText, errorText } from "../../shell/api.js";
import { el } from "../../shell/dom.js";
import { icon } from "../../shell/icons.js";
import { t } from "../../shell/i18n.js";
import { showToast } from "../../shell/toast.js";
import { askConsent } from "../learn-consent.js";
import { waitForJob } from "./curation-jobs.js";

/** The kind of the embed job in the queue. */
const EMBED_KIND = "ml_embed";

/**
 * Say where an embed job is: waiting for another job, downloading the weights, or how many images are done.
 * @param {Object} job - the job as the queue gives it (`state` and `progress`).
 * @returns {string} the translated line.
 */
export function embedProgressText(job) {
  const { done = 0, total = 0, phase = null } = job.progress ?? {};
  if (job.state === "queued") {
    return t("ui.curation.embed_queued");
  }
  if (phase === "download") {
    return t("ui.curation.embed_downloading");
  }
  return total > 0 ? t("ui.curation.embed_progress", { done, total }) : t("ui.curation.embed_started");
}

/**
 * Run the embed job from the block: the button stays off and the line under it follows the job until it ends;
 * when it fails the block says why and the button becomes a retry.
 * @param {Object} parts - the button, the progress line and the failure notice of the block.
 * @param {Function} run - starts the job (or joins the one that runs) and resolves when it ended, to the reason
 *   it failed or null; it is given the function that shows the progress.
 * @returns {Promise<void>} resolves when the job ended.
 */
async function startEmbed(parts, run) {
  const { button, status, failure } = parts;
  button.disabled = true;
  failure.hidden = true;
  status.textContent = t("ui.curation.embed_started");
  status.hidden = false;
  try {
    const reason = await run((job) => {
      status.textContent = embedProgressText(job);
    });
    if (reason) {
      failure.textContent = t("ui.curation.embed_failed", { reason });
      failure.hidden = false;
      button.textContent = t("ui.retry");
    }
  } finally {
    button.disabled = false;
    status.hidden = true;
  }
}

/**
 * Find the embed job of a project that is queued or runs, so a block drawn again (after a reload, or a change of
 * check) follows it instead of offering to start another one.
 * @param {string} projectId - the project.
 * @returns {Promise<Object|null>} the job, or null when none is queued or runs (or the queue cannot be read).
 */
export async function findEmbedJob(projectId) {
  const query = `project=${encodeURIComponent(projectId)}&kind=${EMBED_KIND}&state=queued&state=running`;
  try {
    const { jobs } = await api(`/api/jobs?${query}`, { quiet: true });
    return jobs[0] ?? null;
  } catch {
    return null;  // the button stays as it is: pressing it joins the job the server already runs
  }
}

/**
 * Draw the one empty state of the map before the images are embedded: an icon, what the map shows, the button
 * that embeds the images and a note on the weights. While the job runs (also one started before the block was
 * drawn) the button is off and a line says how far it is.
 * @param {Function} run - starts the job, or joins the one that runs; it is given the function that shows the
 *   progress and resolves when the job ended, to the reason it failed or null.
 * @param {string} projectId - the project, to find a job that already runs.
 * @returns {HTMLElement} the block.
 */
export function embedBlock(run, projectId) {
  const parts = {
    button: el("button", { type: "button", class: "btn btn-primary cur-embed", text: t("ui.curation.embed_run") }),
    status: el("p", { class: "muted cur-embed-progress", role: "status", hidden: true }),
    failure: el("p", { class: "notice notice-error cur-embed-error", role: "alert", hidden: true }),
  };
  parts.button.addEventListener("click", () => startEmbed(parts, run));
  findEmbedJob(projectId).then((job) => job && !parts.button.disabled && startEmbed(parts, run));
  return el(
    "div",
    { class: "empty cur-embed-block" },
    el("span", { class: "empty-icon", "aria-hidden": "true" }, icon("layers")),
    el("p", { text: t("ui.curation.map.empty_lead") }),
    parts.failure,
    parts.button,
    parts.status,
    el("p", { class: "muted cur-embed-note", text: t("ui.curation.map.empty_note") }),
  );
}

/**
 * Draw the sentence of a check that needs the embeddings while there are none: they are made from the map.
 * @returns {HTMLElement} the sentence.
 */
export function embedNote() {
  return el("p", { class: "muted", text: t("ui.curation.embed_on_map") });
}

/**
 * Queue the embed job, asking for the consent to download the weights when the server needs it.
 * @param {string} projectId - the project.
 * @param {boolean} consent - true when the person already agreed to the download.
 * @returns {Promise<Object|null>} the queued job, or null when it was refused or could not start.
 */
async function queueEmbed(projectId, consent) {
  try {
    return await api(`/api/projects/${projectId}/ml/embed`, { method: "POST", body: { consent }, quiet: true });
  } catch (error) {
    if (!(error instanceof ApiError)) {
      throw error;
    }
    if (error.code === "weights_consent_required" && !consent) {
      return (await askConsent(error.params, "ui.curation.embed_consent_accept")) ? queueEmbed(projectId, true) : null;
    }
    showToast(errorText(error), { kind: "error" });
    return null;
  }
}

/**
 * Embed the images of a project and wait for the job; a job that is already queued or runs is followed instead
 * of queueing another one.
 * @param {string} projectId - the project.
 * @param {Function} [onProgress] - called with the job at each poll while it is queued or runs.
 * @returns {Promise<{done: boolean, failed: (string|null)}>} `done` when the job ended well (the findings can be
 *   read again); `failed`, the reason when the job failed.
 */
export async function runEmbed(projectId, onProgress = null) {
  const running = await findEmbedJob(projectId);
  const job = running ?? (await queueEmbed(projectId, false));
  if (job === null) {
    return { done: false, failed: null };
  }
  if (running === null) {
    showToast(t("ui.curation.embed_started"), { kind: "ok" });
  }
  onProgress?.(job);
  const ended = await waitForJob(job.id, onProgress);
  const failed = ended?.state === "failed" ? codeText(ended.error_code ?? "unknown", ended.error_params ?? {}) : null;
  return { done: ended?.state === "done", failed };
}

/**
 * Embed the images of the project and read the tab again when the job ends well. A block drawn again while
 * the job runs (a change of check redraws the map) joins the same run and shows its progress from then on.
 * @param {Object} s - the state of the tab (`embedding` holds the run, `embedProgress` the block drawn last).
 * @param {Function} onProgress - shows the progress of the job in the block drawn last.
 * @param {Function} reload - reads the tab again; resolves when it is drawn.
 * @returns {Promise<string|null>} resolves once the job ended and the tab is drawn: why the job failed,
 *   or null.
 */
export function joinEmbed(s, onProgress, reload) {
  s.embedProgress = onProgress;
  s.embedding ??= embedAndReload(s, reload).finally(() => {
    s.embedding = null;
  });
  return s.embedding;
}

/**
 * Run the embed job, sending its progress to the block drawn last, and read the tab again when it ends well.
 * @param {Object} s - the state of the tab.
 * @param {Function} reload - reads the tab again.
 * @returns {Promise<string|null>} the reason the job failed, or null.
 */
async function embedAndReload(s, reload) {
  const result = await runEmbed(s.project.id, (job) => s.embedProgress?.(job));
  if (result.done) {
    await reload();
  }
  return result.failed;
}
