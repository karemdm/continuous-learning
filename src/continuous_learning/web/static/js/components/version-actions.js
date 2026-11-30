/**
 * What a person can do with a version: make it current (always asked first, never automatic), run the current
 * fine-tuned version again on the images nobody labeled, and export it to ONNX in a folder of this computer. Each
 * action talks to the API and reports in words; the dialogs have a visible Close and keep the errors beside the field
 * they are about.
 * @module components/version-actions
 */

import { ApiError, api, codeText, errorText } from "../shell/api.js";
import { openDialog } from "../shell/dialog.js";
import { el } from "../shell/dom.js";
import { createFolderWarning } from "../shell/folder-warning.js";
import { t } from "../shell/i18n.js";
import { pollJob } from "../shell/poll.js";
import { readSetting, writeSetting } from "../shell/store.js";
import { showToast } from "../shell/toast.js";

const FOLDER_KEY = "model_export_folder";

/**
 * Follow a job to its end and tell what happened.
 * @param {Object} job - the job the API answered.
 * @param {AbortSignal} signal - aborted when the page is left.
 * @param {Function} onUpdate - called with the job at every reading.
 * @returns {Promise<Object|null>} the finished job, or null when the page was left.
 */
export function followJob(job, signal, onUpdate = () => undefined) {
  return pollJob(job.id, onUpdate, signal);
}

/**
 * Ask whether a version becomes the current one, and say what that does.
 * @param {Object} options - what to show.
 * @param {number} options.number - the version.
 * @param {number|null} options.current - the version that is current now.
 * @param {boolean} options.answers - the version kept answers that will be written as suggestions.
 * @returns {Promise<boolean>} true when the person confirmed.
 */
export function confirmMakeCurrent({ number, current, answers }) {
  return new Promise((resolve) => {
    let answered = false;
    openDialog({
      title: t("ui.models.current.title", { model: number }),
      body: el("div", { class: "form" }, el("p", { text: t("ui.models.current.body", { model: number }) }), el("ul", { class: "learn-consent-facts" }, el("li", { text: current === null ? t("ui.models.current.from_none") : t("ui.models.current.from", { model: current }) }), el("li", { text: answers ? t("ui.models.current.writes") : t("ui.models.current.writes_none") }), el("li", { text: t("ui.models.current.labels") }))),
      actions: [{ label: t("ui.models.current.confirm", { model: number }), kind: "primary", onClick: () => {
        answered = true;
        resolve(true);
      } }],
      onClose: () => {
        if (!answered) {
          resolve(false);
        }
      },
    });
  });
}

/**
 * Make a version current and follow the job that writes its suggestions.
 * @param {Object} ctx - what the page knows (`base`, `signal`, `reload`).
 * @param {number} number - the version.
 * @returns {Promise<void>} resolves when the suggestions are written (or the request was refused).
 */
export async function makeCurrent(ctx, number) {
  let answer;
  try {
    answer = await api(`${ctx.base}/models/${number}/current`, { method: "POST" });
  } catch (error) {
    return;
  }
  await ctx.reload();
  if (answer.job === null) {
    showToast(t("ui.models.current.done_none", { model: number }), { kind: "ok" });
    return;
  }
  const ended = await followJob(answer.job, ctx.signal);
  if (ended === null) {
    return;
  }
  await ctx.reload();
  if (ended.state === "done") {
    showToast(t("ui.models.current.done", { model: number }), { kind: "ok" });
  } else {
    showToast(ended.state === "cancelled" ? t("ui.models.train.cancelled") : codeText(ended.error_code ?? "unknown", ended.error_params ?? {}), { kind: "error" });
  }
}

/**
 * Run the current fine-tuned version again on every image nobody labeled.
 * @param {Object} ctx - what the page knows (`base`, `signal`, `reload`).
 * @param {number} number - the current version.
 * @param {Function} onUpdate - called with the job at every reading (the card shows the progress).
 * @returns {Promise<Object|null>} the finished job, or null when it was refused or the page was left.
 */
export async function predictCurrent(ctx, number, onUpdate) {
  let job;
  try {
    job = await api(`${ctx.base}/predict`, { method: "POST", body: { model: number, device: "auto" } });
  } catch (error) {
    return null;
  }
  const ended = await followJob(job, ctx.signal, onUpdate);
  if (ended === null) {
    return null;
  }
  await ctx.reload();
  if (ended.state === "done") {
    showToast(t("ui.models.predict.done", { model: number }), { kind: "ok" });
  } else if (ended.state === "failed") {
    showToast(codeText(ended.error_code ?? "unknown", ended.error_params ?? {}), { kind: "error" });
  }
  return ended;
}

/**
 * Open the dialog that exports a version to ONNX.
 * @param {Object} ctx - what the page knows (`base`, `signal`).
 * @param {number} number - the version.
 */
export function openModelExport(ctx, number) {
  const folder = el("input", { class: "input", id: "model-export-folder", type: "text", autocomplete: "off", spellcheck: "false", autocapitalize: "off", value: readSetting(FOLDER_KEY, ""), placeholder: t("ui.export.folder.placeholder"), "aria-describedby": "model-export-help model-export-error" });
  const error = el("p", { class: "field-error", id: "model-export-error", role: "alert" });
  const warning = createFolderWarning();
  const body = el("div", { class: "form" }, el("p", { text: t("ui.models.export.intro", { model: number }) }), el("div", { class: "field" }, el("label", { class: "field-label", for: "model-export-folder", text: t("ui.export.folder.label") }), folder, error), el("p", { class: "muted", id: "model-export-help", text: t("ui.models.export.help") }), el("p", { class: "muted", text: t("ui.export.never") }));

  /**
   * Ask the server to export; a refusal is written under the field and the dialog stays open.
   * @returns {Promise<boolean|undefined>} false keeps the dialog open.
   */
  async function start() {
    error.textContent = "";
    folder.removeAttribute("aria-invalid");
    const typed = folder.value.trim();
    if (typed === "") {
      error.textContent = t("ui.export.folder.empty");
      folder.setAttribute("aria-invalid", "true");
      folder.focus();
      return false;
    }
    try {
      const job = await api(`${ctx.base}/models/${number}/export`, { method: "POST", body: { folder: typed, confirmed: warning.confirmed(typed) }, quiet: true });
      writeSetting(FOLDER_KEY, typed);
      window.setTimeout(() => finishExport(ctx, job, number), 0);
      return undefined;
    } catch (failure) {
      if (!(failure instanceof ApiError)) {
        throw failure;
      }
      error.textContent = errorText(failure);
      warning.note(failure, typed);
      folder.setAttribute("aria-invalid", "true");
      folder.focus();
      return false;
    }
  }

  folder.addEventListener("keydown", (event) => {
    if (event.key === "Enter") {
      event.preventDefault();
      document.querySelector("dialog[open] .dialog-foot .btn-primary")?.click();
    }
  });
  openDialog({ title: t("ui.models.export.title", { model: number }), body, initialFocus: "#model-export-folder", actions: [{ label: t("ui.models.export.start"), kind: "primary", onClick: start }] });
}

/**
 * Follow an export job and tell where the files went.
 * @param {Object} ctx - what the page knows (`signal`).
 * @param {Object} job - the queued job.
 * @param {number} number - the version.
 * @returns {Promise<void>} resolves when the export ended.
 */
async function finishExport(ctx, job, number) {
  const ended = await followJob(job, ctx.signal);
  if (ended === null) {
    return;
  }
  if (ended.state === "done") {
    showToast(t("ui.models.export.done", { model: number, folder: ended.params?.folder ?? "" }), { kind: "ok" });
  } else if (ended.state === "failed") {
    showToast(codeText(ended.error_code ?? "unknown", ended.error_params ?? {}), { kind: "error" });
  }
}
