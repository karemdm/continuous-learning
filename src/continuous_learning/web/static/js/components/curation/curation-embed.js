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

/**
 * Draw the one empty state of the map before the images are embedded: an icon, what the map shows, the button
 * that embeds the images and a note on the weights. When the job fails, the block says why and the button
 * becomes a retry.
 * @param {Function} run - called when the button is pressed; it resolves when the job ended, to the reason it
 *   failed or null.
 * @returns {HTMLElement} the block.
 */
export function embedBlock(run) {
  const button = el("button", { type: "button", class: "btn btn-primary cur-embed", text: t("ui.curation.embed_run") });
  const failure = el("p", { class: "notice notice-error cur-embed-error", role: "alert", hidden: true });
  button.addEventListener("click", async () => {
    button.disabled = true;
    failure.hidden = true;
    try {
      const reason = await run();
      if (reason) {
        failure.textContent = t("ui.curation.embed_failed", { reason });
        failure.hidden = false;
        button.textContent = t("ui.retry");
      }
    } finally {
      button.disabled = false;
    }
  });
  return el(
    "div",
    { class: "empty cur-embed-block" },
    el("span", { class: "empty-icon", "aria-hidden": "true" }, icon("layers")),
    el("p", { text: t("ui.curation.map.empty_lead") }),
    failure,
    button,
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
 * Embed the images of a project and wait for the job.
 * @param {string} projectId - the project.
 * @returns {Promise<{done: boolean, failed: (string|null)}>} `done` when the job ended well (the findings can be
 *   read again); `failed`, the reason when the job failed.
 */
export async function runEmbed(projectId) {
  const job = await queueEmbed(projectId, false);
  if (job === null) {
    return { done: false, failed: null };
  }
  showToast(t("ui.curation.embed_started"), { kind: "ok" });
  const ended = await waitForJob(job.id);
  const failed = ended?.state === "failed" ? codeText(ended.error_code ?? "unknown", ended.error_params ?? {}) : null;
  return { done: ended?.state === "done", failed };
}
