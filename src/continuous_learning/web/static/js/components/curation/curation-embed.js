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
 * that embeds the images and a note on the weights.
 * @param {Function} run - called when the button is pressed; it resolves when the job ended.
 * @returns {HTMLElement} the block.
 */
export function embedBlock(run) {
  const button = el("button", { type: "button", class: "btn btn-primary cur-embed", text: t("ui.curation.embed_run") });
  button.addEventListener("click", async () => {
    button.disabled = true;
    try {
      await run();
    } finally {
      button.disabled = false;
    }
  });
  return el(
    "div",
    { class: "empty cur-embed-block" },
    el("span", { class: "empty-icon", "aria-hidden": "true" }, icon("layers")),
    el("p", { text: t("ui.curation.map.empty_lead") }),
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
 * @returns {Promise<boolean>} true when the job ended well (the findings can be read again).
 */
export async function runEmbed(projectId) {
  const job = await queueEmbed(projectId, false);
  if (job === null) {
    return false;
  }
  showToast(t("ui.curation.embed_started"), { kind: "ok" });
  const ended = await waitForJob(job.id);
  if (ended?.state === "failed") {
    showToast(codeText(ended.error_code ?? "unknown", ended.error_params ?? {}), { kind: "error" });
  }
  return ended?.state === "done";
}
