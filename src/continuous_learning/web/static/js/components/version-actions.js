/**
 * What a person can do with a version: make it current (always asked first, never automatic), delete it (the
 * confirmation says what goes; the current one and one that a job uses are refused with the reason), run the current
 * fine-tuned version again on the images nobody labeled, and export it to ONNX in a folder. Each
 * action talks to the API and reports in words; the dialogs have a visible Close and keep the errors beside the field
 * they are about.
 * @module components/version-actions
 */

import { ApiError, api, codeText, errorText, report } from "../shell/api.js";
import { askDialog, closeOpenDialog, openDialog } from "../shell/dialog.js";
import { el } from "../shell/dom.js";
import { createFolderWarning } from "../shell/folder-warning.js";
import { formatNumber } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { levelCounts } from "../shell/measure.js";
import { FINISHED_STATES, pollJob, reportOnce } from "../shell/poll.js";
import { readSetting, writeSetting } from "../shell/store.js";
import { showToast } from "../shell/toast.js";
import { busyText } from "./delete-impact.js";
import { suggestAction } from "./suggest-new.js";
import { createPathPicker, exportFolderExample } from "./path-picker.js";
import { showPathToast } from "./path-line.js";

const FOLDER_KEY = "model_export_folder";
const EXPORT_KIND = "ml_export_model";

/**
 * The preference that remembers the folder of the last ONNX export of a project.
 * @param {string} projectId - the project id.
 * @returns {string} the name of the preference.
 */
function folderKey(projectId) {
  return `${FOLDER_KEY}:${projectId}`;
}

/**
 * Follow a job to its end and tell what happened.
 * @param {Object} job - the job the API answered.
 * @param {AbortSignal} signal - aborted when the page is left.
 * @param {Function} onUpdate - called with the job at every reading.
 * @returns {Promise<Object|null>} the finished job, or null when the page was left.
 */
function followJob(job, signal, onUpdate = () => undefined) {
  return pollJob(job.id, onUpdate, signal);
}

/**
 * Tell whether making a version current shows suggestions: it must have answered some image nobody labeled (its
 * answers on the images kept to measure stay held back).
 * @param {Object|undefined} card - the card of the version.
 * @returns {boolean} true when it made at least one suggestion.
 */
export function writesSuggestions(card) {
  const counts = levelCounts(card?.suggested);
  return counts.likely + counts.uncertain + counts.dontKnow > 0;
}

/**
 * Ask whether a version becomes the current one, and say what that does.
 * @param {Object} options - what to show.
 * @param {number} options.number - the version.
 * @param {number|null} options.current - the current version now, the one that suggests (the pinned one, else the
 *   newest), or null when none suggests.
 * @param {boolean} options.answers - the version has suggestions to write (`writesSuggestions`).
 * @returns {Promise<boolean>} true when the person confirmed.
 */
export function confirmMakeCurrent({ number, current, answers }) {
  const from = current === null ? t("ui.models.current.from_none") : t(current === number ? "ui.models.current.from_same" : "ui.models.current.from", { model: current });
  const facts = el(
    "ul",
    { class: "learn-consent-facts" },
    el("li", { text: from }),
    el("li", { text: answers ? t("ui.models.current.writes") : t("ui.models.current.writes_none") }),
    el("li", { text: t("ui.models.current.labels") }),
  );
  return askDialog({
    title: t("ui.models.current.title", { model: number }),
    body: el("div", { class: "form" }, el("p", { text: t("ui.models.current.body", { model: number }) }), facts),
    action: { label: t("ui.models.current.confirm", { model: number }), kind: "primary" },
  });
}

/**
 * Make a version current and follow the job that writes its suggestions.
 * @param {Object} ctx - what the page knows (`base`, `signal`, `reload`).
 * @param {number} number - the version.
 * @param {boolean} [writes=true] - the version has suggestions to write (`writesSuggestions`).
 * @returns {Promise<void>} resolves when the suggestions are written (or the request was refused).
 */
export async function makeCurrent(ctx, number, writes = true) {
  let answer;
  try {
    answer = await api(`${ctx.base}/models/${number}/current`, { method: "POST" });
  } catch (error) {
    return;
  }
  await ctx.reload();
  if (answer.job === null) {
    showToast(t("ui.models.current.done_none", { model: number }), { kind: "ok", ...(await suggestAction(ctx.base)) });
    return;
  }
  const ended = await followJob(answer.job, ctx.signal);
  if (ended === null) {
    return;
  }
  await ctx.reload();
  if (ended.state === "done") {
    showToast(t(writes ? "ui.models.current.done" : "ui.models.current.done_none", { model: number }), { kind: "ok", ...(await suggestAction(ctx.base)) });
  } else if (ended.state === "cancelled") {
    showToast(t("ui.models.current.cancelled", { model: number }), { kind: "info" });
  } else {
    showToast(codeText(ended.error_code ?? "unknown", ended.error_params ?? {}), { kind: "error" });
  }
}

/**
 * Send the delete of a version.
 * @param {{ctx: Object, number: number, error: HTMLElement}} state - the dialog: what the page knows (`base`,
 *   `reload`), the version, and the paragraph for a refusal.
 * @returns {Promise<boolean|undefined>} false (keeps the dialog open) when the API refused.
 */
async function sendDeleteVersion(state) {
  const { ctx, number, error } = state;
  error.textContent = "";
  try {
    await api(`${ctx.base}/models/${number}`, { method: "DELETE", quiet: true });
  } catch (failure) {
    if (!(failure instanceof ApiError)) {
      throw failure;
    }
    error.textContent = errorText(failure);
    return false;
  }
  showToast(t("ui.models.delete.done", { model: number }), { kind: "ok" });
  window.setTimeout(() => ctx.reload(), 0);
  return undefined;
}

/**
 * Open the confirmation to delete a version. It reads what goes first, so the numbers are the real ones (with the
 * images that lose a pending suggestion of it: deleting removes them, never a label); the current
 * version and one that a job of the queue is using are refused up front, with the reason in words, and the button
 * stays disabled.
 * @param {Object} ctx - what the page knows (`base`, `reload`).
 * @param {number} number - the version.
 * @returns {Promise<void>} resolves when the dialog is open (or the version could not be read).
 */
export async function deleteVersionDialog(ctx, number) {
  let impact;
  try {
    impact = await api(`${ctx.base}/models/${number}/impact`, { quiet: true });
  } catch (failure) {
    report(failure);
    await ctx.reload();  // the version is gone already: the lists read the versions again
    return;
  }
  const suggestions = impact.suggestions ?? 0;
  const facts = [
    t("ui.models.delete.examples", { count: impact.examples, n: formatNumber(impact.examples) }),
    t("ui.models.delete.answers", { count: impact.answers, n: formatNumber(impact.answers) }),
    suggestions > 0 ? t("ui.models.delete.suggestions", { count: suggestions, n: formatNumber(suggestions) }) : t("ui.models.delete.no_suggestions"),
  ];
  const refusal = impact.current ? t("error.model_is_current", { model: number }) : busyText(impact);
  const error = el("p", { class: "field-error", role: "alert", text: refusal });
  const body = el("div", { class: "form" }, el("p", { text: t("ui.models.delete.body", { model: number }) }), el("ul", { class: "impact-list" }, ...facts.map((text) => el("li", { text }))), el("p", { class: "muted", text: t("ui.models.delete.stays", { model: number }) }), error);

  const state = { ctx, number, error };
  const dialog = openDialog({ title: t("ui.models.delete.title", { model: number }), body, actions: [{ label: t("ui.models.delete.confirm", { model: number }), kind: "danger", onClick: () => sendDeleteVersion(state) }] });
  if (refusal) {
    dialog.element.querySelector(".btn-danger").disabled = true;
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
 * Ask the server to export; a refusal is written under the field and the dialog stays open, else the dialog closes
 * and messages follow the job.
 * @param {{ctx: Object, number: number, folder: HTMLInputElement, error: HTMLElement, warning: Object, status: HTMLElement}} state
 *   - the dialog: what the page knows (`base`, `project`, `signal`), the version, the folder field, the paragraph for a
 *   refusal, the folder warning and the status line.
 * @returns {Promise<boolean|undefined>} false keeps the dialog open.
 */
async function startExport(state) {
  const { ctx, number, folder, error, warning, status } = state;
  state.install?.remove();
  error.textContent = "";
  folder.removeAttribute("aria-invalid");
  const typed = folder.value.trim();
  if (typed === "") {
    error.textContent = t("ui.export.folder.empty");
    folder.setAttribute("aria-invalid", "true");
    folder.focus();
    return false;
  }
  status.textContent = t("ui.models.export.checking");
  folder.disabled = true;
  let job;
  try {
    job = await api(`${ctx.base}/models/${number}/export`, { method: "POST", body: { folder: typed, confirmed: warning.confirmed(typed) }, quiet: true });
  } catch (failure) {
    folder.disabled = false;
    status.textContent = "";
    if (!(failure instanceof ApiError)) {
      throw failure;
    }
    error.textContent = errorText(failure);
    warning.note(failure, typed);
    if (failure.code === "export_not_installed") {
      offerInstall(state);
    }
    folder.setAttribute("aria-invalid", "true");
    folder.focus();
    return false;
  }
  writeSetting(folderKey(ctx.project.id), typed);
  finishExport(ctx, job, number);
  return undefined;
}

/**
 * Offer, under the refusal, to install what the export needs (the `onnx` component) and then to export: the text
 * says what is installed, from where, and under which licences, so pressing the button is the consent.
 * @param {Object} state - the dialog (see `startExport`); `install` keeps the offer so a new try removes it.
 */
function offerInstall(state) {
  const button = el("button", { type: "button", class: "btn btn-primary btn-sm", text: t("ui.models.export.install_go") });
  state.install = el("div", { class: "form", id: "model-export-install" }, el("p", { text: t("ui.models.export.install_body") }), el("p", { class: "muted", text: t("ui.models.export.install_licence") }), el("div", {}, button));
  button.addEventListener("click", () => installAndExport(state, button));
  state.error.after(state.install);
}

/**
 * Install the `onnx` component as a job in the ML environment, then export; a refusal or a failure is written
 * under the field and the offer stays.
 * @param {Object} state - the dialog (see `startExport`).
 * @param {HTMLButtonElement} button - the button of the offer, off while the installation runs.
 * @returns {Promise<void>} resolves when the export was started again, or the installation did not end well.
 */
async function installAndExport(state, button) {
  const { ctx, error, status } = state;
  button.disabled = true;
  error.textContent = "";
  status.textContent = t("ui.models.export.installing");
  let ended;
  try {
    const job = await api("/api/ml/install-extra", { method: "POST", body: { extra: "onnx", consent: true }, quiet: true });
    ended = await pollJob(job.id, () => {}, ctx.signal);
  } catch (failure) {
    if (!(failure instanceof ApiError)) {
      throw failure;
    }
    ended = { state: "refused", failure };
  }
  if (ended === null) {
    return;
  }
  if (ended.state !== "done") {
    status.textContent = "";
    button.disabled = false;
    const failed = ended.state === "failed" ? codeText(ended.error_code ?? "unknown", ended.error_params ?? {}) : t("ui.models.export.install_cancelled");
    error.textContent = ended.failure ? errorText(ended.failure) : failed;
    return;
  }
  if ((await startExport(state)) === undefined) {
    closeOpenDialog();
  }
}

/**
 * Open the dialog that exports a version to ONNX.
 * @param {Object} ctx - what the page knows (`base`, `project`, `signal`).
 * @param {number} number - the version.
 */
export function openModelExport(ctx, number) {
  const folder = el("input", { class: "input", id: "model-export-folder", type: "text", autocomplete: "off", spellcheck: "false", autocapitalize: "off", value: readSetting(folderKey(ctx.project.id), ""), placeholder: exportFolderExample(), "aria-describedby": "model-export-help model-export-error" });
  const picker = createPathPicker({ input: folder, id: "model-export-picker", create: true, needsEmpty: true });
  const error = el("p", { class: "field-error", id: "model-export-error", role: "alert" });
  const warning = createFolderWarning();
  const status = el("p", { class: "muted", id: "model-export-status", role: "status", "aria-live": "polite" });
  const body = el("div", { class: "form" }, el("p", { text: t("ui.models.export.intro", { model: number }) }), el("div", { class: "field" }, el("label", { class: "field-label", for: "model-export-folder", text: t("ui.export.folder.label") }), picker.row, error), el("p", { class: "muted", id: "model-export-help", text: t("ui.export.folder.help") }), el("p", { class: "muted", text: t("ui.models.export.help") }), status);

  const state = { ctx, number, folder, error, warning, status };
  folder.addEventListener("keydown", (event) => {
    if (event.key === "Enter") {
      event.preventDefault();
      document.querySelector("dialog[open] .dialog-foot .btn-primary")?.click();
    }
  });
  openDialog({ title: t("ui.models.export.title", { model: number }), body, initialFocus: "#model-export-folder", actions: [{ label: t("ui.export.start"), kind: "primary", onClick: () => startExport(state) }] });
}

/**
 * Say where the files of a finished export are.
 * @param {number} number - the version.
 * @param {Object} ended - the finished job.
 * @returns {string} the sentence: the folder, the two files, and whether the written file was checked or not.
 */
function exportedText(number, ended) {
  const folder = ended.result?.folder ?? ended.params?.folder ?? "";
  const text = t("ui.models.export.done", { model: number, folder });
  const check = ended.result?.check;
  if (check === "passed") {
    return `${text} ${t("ui.models.export.checked")}`;
  }
  return check === "skipped" ? `${text} ${t("ui.models.export.not_checked")}` : text;
}

/**
 * After a reload, follow again the ONNX exports of the type still in the queue: the dialog that started them is gone,
 * so a message tells how each one ends.
 * @param {Object} ctx - what the page knows (`project`, `signal`).
 * @param {Object[]} jobs - the jobs of the project, as `GET /api/jobs` gives them.
 */
export function resumeModelExports(ctx, jobs) {
  for (const job of jobs) {
    if (job.kind === EXPORT_KIND && job.params?.type === ctx.project.type && !FINISHED_STATES.includes(job.state)) {
      finishExport(ctx, job, job.params.model);
    }
  }
}

/**
 * Follow an export job and tell where the files went (a message that stays until it is closed).
 * @param {Object} ctx - what the page knows (`signal`).
 * @param {Object} job - the queued job.
 * @param {number} number - the version.
 * @returns {Promise<Object|null|undefined>} the finished job, null when the page was left, or undefined when another
 *   report already follows the job.
 */
function finishExport(ctx, job, number) {
  return reportOnce(job.id, () => reportExport(ctx, job, number));
}

/**
 * Say that an export runs, follow it and tell how it ended.
 * @param {Object} ctx - what the page knows (`signal`).
 * @param {Object} job - the queued job.
 * @param {number} number - the version.
 * @returns {Promise<Object|null>} the finished job, or null when the page was left.
 */
async function reportExport(ctx, job, number) {
  showToast(t("ui.models.export.working", { model: number }), { kind: "info" });
  const ended = await followJob(job, ctx.signal);
  if (ended === null) {
    return null;
  }
  if (ended.state === "done") {
    showPathToast(exportedText(number, ended), ended.result?.folder ?? ended.params?.folder ?? "", ended.result?.check === "skipped" ? "warn" : "ok");
  } else if (ended.state === "failed") {
    showToast(codeText(ended.error_code ?? "unknown", ended.error_params ?? {}), { kind: "error" });
  } else {
    showToast(t("ui.models.export.cancelled"), { kind: "info" });
  }
  return ended;
}
