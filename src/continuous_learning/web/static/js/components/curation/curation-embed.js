/**
 * The embed job as Curation starts it: the empty state of the map with its button, the sentence of a check that needs
 * the embeddings, the consent step when the weights are not downloaded yet, and the wait for the job, after which the
 * screen reads its findings again.
 * @module components/curation/curation-embed
 */

import { ApiError, api, codeText, errorText } from "../../shell/api.js";
import { el } from "../../shell/dom.js";
import { formatNumber } from "../../shell/format.js";
import { icon } from "../../shell/icons.js";
import { t } from "../../shell/i18n.js";
import { FINISHED_STATES, pollJob } from "../../shell/poll.js";
import { showToast } from "../../shell/toast.js";
import { componentInstallBox, componentName } from "../components-available.js";
import { askConsent } from "../learn-consent.js";

/** The kind of the embed job in the queue. */
const EMBED_KIND = "ml_embed";
/** The error of a network whose component is not installed: the block then offers to install it. */
const NEEDS_COMPONENT = "component_not_installed";

/**
 * Say where an embed job is: queued, waiting for the jobs before it, downloading the weights, or how many images are
 * done.
 * @param {Object} job - the job as the queue gives it (`state`, `progress` and, read by its id, `ahead`).
 * @returns {string} the translated line.
 */
export function embedProgressText(job) {
  const { done = 0, total = 0, phase = null } = job.progress ?? {};
  if (job.state === "queued") {
    const ahead = job.ahead ?? 0;
    return ahead > 0 ? t("ui.curation.embed_waiting", { count: formatNumber(ahead) }) : t("ui.curation.embed_queued");
  }
  if (phase === "download") {
    return t("ui.curation.embed_downloading");
  }
  return total > 0 ? t("ui.curation.embed_progress", { done, total }) : t("ui.curation.embed_started");
}

/**
 * Say in the block which component the embeddings need, with its Install button in place; once it is installed the
 * images are embedded.
 * @param {Object} parts - see `startEmbed`.
 * @param {string} extra - the component that is not installed.
 * @param {Function} run - see `startEmbed`.
 * @returns {Promise<void>} resolves when the line and the button are drawn.
 */
async function offerInstall(parts, extra, run) {
  const box = await componentInstallBox(extra, { onInstalled: () => startEmbed(parts, run) });
  parts.needs.replaceChildren(el("p", { text: t("ui.curation.needs_component", { name: componentName(extra) }) }), ...(box ? [box] : []));
  parts.needs.hidden = false;
}

/**
 * Run the embed job from the block: the button stays off and the line under it follows the job until it ends;
 * when it fails the block says why and the button becomes a retry; when a component is missing the block names it
 * with its Install button.
 * @param {Object} parts - the button, the progress line, the failure notice and the component line of the block.
 * @param {Function} run - starts the job (or joins the one that runs) and resolves when it ended, to the reason
 *   it failed, `{needs}` (the component that is not installed) or null; it is given the function that shows the
 *   progress.
 * @returns {Promise<void>} resolves when the job ended.
 */
async function startEmbed(parts, run) {
  const { button, status, failure } = parts;
  button.disabled = true;
  failure.hidden = true;
  parts.needs.hidden = true;
  try {
    const reason = await run((job) => {
      status.hidden = false;  // only once the job is queued, never behind the consent of the weights
      status.textContent = embedProgressText(job);
    });
    if (reason?.needs !== undefined) {
      await offerInstall(parts, reason.needs, run);
    } else if (reason) {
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
async function findEmbedJob(projectId) {
  const query = `project=${encodeURIComponent(projectId)}&kind=${EMBED_KIND}&state=queued&state=running`;
  try {
    const { jobs } = await api(`/api/jobs?${query}`, { quiet: true });
    return jobs[0] ?? null;
  } catch {
    return null;  // the button stays as it is: pressing it joins the job the server already runs
  }
}

/**
 * Create the parts of an embed block (button, progress line, failure and component notices) and wire the button.
 * @param {Function} run - see `embedBlock`.
 * @param {string} projectId - the project, to find a job that already runs.
 * @returns {Object} the parts, as `startEmbed` takes them.
 */
function embedParts(run, projectId) {
  const parts = {
    button: el("button", { type: "button", class: "btn btn-primary cur-embed", text: t("ui.curation.embed_run") }),
    status: el("p", { class: "muted cur-embed-progress", role: "status", hidden: true }),
    failure: el("p", { class: "notice notice-error cur-embed-error", role: "alert", hidden: true }),
    needs: el("div", { class: "notice cur-embed-needs", "data-needs-component": "", hidden: true }),
  };
  parts.button.addEventListener("click", () => startEmbed(parts, run));
  findEmbedJob(projectId).then((job) => job && !parts.button.disabled && startEmbed(parts, run));
  return parts;
}

/**
 * Draw the one empty state of the map before the images are embedded: an icon, what the map shows, the button
 * that embeds the images and a note on the weights. While the job runs (also one started before the block was
 * drawn) the button is off and a line says how far it is.
 * @param {Function} run - starts the job, or joins the one that runs; it is given the function that shows the
 *   progress and resolves when the job ended, to the reason it failed or null.
 * @param {string} projectId - the project, to find a job that already runs.
 * @param {string} [lead] - the key of the sentence above the button.
 * @returns {HTMLElement} the block.
 */
export function embedBlock(run, projectId, lead = "ui.curation.map.empty_lead") {
  const parts = embedParts(run, projectId);
  return el(
    "div",
    { class: "empty cur-embed-block" },
    el("span", { class: "empty-icon", "aria-hidden": "true" }, icon("scatter")),
    el("p", { text: t(lead) }),
    parts.failure,
    parts.needs,
    parts.button,
    parts.status,
    el("p", { class: "muted cur-embed-note", text: t("ui.curation.map.empty_note") }),
  );
}

/**
 * Draw the line over a map that leaves some images of the scope out: how many are on it and the button that embeds
 * the others.
 * @param {Function} run - see `embedBlock`.
 * @param {string} projectId - the project, to find a job that already runs.
 * @param {{count: number, total: number}} shown - the images on the map and the images of the scope.
 * @returns {HTMLElement} the block.
 */
export function partialBlock(run, projectId, { count, total }) {
  const parts = embedParts(run, projectId);
  const text = t("ui.curation.map.partial", { count: formatNumber(count), total: formatNumber(total), missing: total - count });
  return el("div", { class: "notice cur-embed-partial" }, el("p", { text }), parts.failure, parts.needs, parts.button, parts.status);
}

/**
 * Draw the sentence of a check that needs the embeddings while there are none: they are made on the Map tab of
 * Data, which a button opens while another tab is shown.
 * @returns {HTMLElement} the sentence.
 */
export function embedNote() {
  const note = el("p", { class: "muted", text: t("ui.curation.embed_on_map") });
  const tab = document.getElementById("data-tab-map");
  if (tab === null || tab.getAttribute("aria-selected") === "true") {
    return note;
  }
  const open = el("button", { type: "button", class: "btn btn-secondary btn-sm", text: t("ui.curation.open_map"), onclick: () => tab.click() });
  return el("div", { class: "cur-embed-note-map" }, note, open);
}

/**
 * Queue the embed job, asking for the consent to download the weights when the server needs it.
 * @param {string} projectId - the project.
 * @param {boolean} consent - true when the person already agreed to the download.
 * @returns {Promise<Object|null>} the queued job, `{needs}` when a component of the network is not installed, or
 *   null when it was refused or could not start.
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
    if (error.code === NEEDS_COMPONENT && error.params?.extra) {
      return { needs: String(error.params.extra) };
    }
    showToast(errorText(error), { kind: "error" });
    return null;
  }
}

/**
 * Embed the images of a project and wait for the job; a job that is already queued or runs is followed instead
 * of queueing another one.
 * @param {string} projectId - the project.
 * @param {AbortSignal} signal - aborting it (the screen is left) stops the wait.
 * @param {Function} [onProgress] - called with the job at each poll while it is queued or runs.
 * @returns {Promise<{done: boolean, failed: (string|null), needs?: string}>} `done` when the job ended well (the
 *   findings can be read again); `failed`, the reason when the job failed; `needs`, the component to install first.
 */
export async function runEmbed(projectId, signal, onProgress = null) {
  const running = await findEmbedJob(projectId);
  const job = running ?? (await queueEmbed(projectId, false));
  if (job === null) {
    return { done: false, failed: null };
  }
  if (job.needs !== undefined) {
    return { done: false, failed: null, needs: job.needs };
  }
  if (running === null) {
    showToast(embedProgressText(job));  // started or queued, not done
  }
  onProgress?.(job);
  const ended = await pollJob(job.id, (polled) => (FINISHED_STATES.includes(polled.state) ? undefined : onProgress?.(polled)), signal);
  const failed = ended?.state === "failed" ? codeText(ended.error_code ?? "unknown", ended.error_params ?? {}) : null;
  return { done: ended?.state === "done", failed };
}

/**
 * Embed the images of the project and read the tab again when the job ends well. A block drawn again while
 * the job runs (a change of check redraws the map) joins the same run and shows its progress from then on.
 * @param {Object} s - the state of the tab (`embedding` holds the run, `embedProgress` the block drawn last).
 * @param {Function} onProgress - shows the progress of the job in the block drawn last.
 * @param {Function} reload - reads the tab again; resolves when it is drawn.
 * @returns {Promise<string|Object|null>} resolves once the job ended and the tab is drawn: why the job failed,
 *   `{needs}` when a component is not installed, or null.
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
 * @returns {Promise<string|Object|null>} the reason the job failed, `{needs}` when a component is not installed, or
 *   null.
 */
async function embedAndReload(s, reload) {
  const result = await runEmbed(s.project.id, s.signal, (job) => s.embedProgress?.(job));
  if (result.done) {
    await reload();
  }
  return result.needs !== undefined ? { needs: result.needs } : result.failed;
}
