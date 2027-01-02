/**
 * The import of the tracks of a video (MOT or CVAT for video 1.1) for a project of boxes. The first dialog is the
 * one of the import with boxes (the format "tracks", see `boxes-dialog-source.js`); this module reads the preview and
 * opens the second one: the video the file goes onto, what it holds, the frames that would be replaced, the boxes
 * that cannot be used, the table of class names (the same as the import with boxes) and the apply. The apply queues a
 * job (it shows in Activity, where it can be cancelled); when it ends a short result is shown and the page reads its
 * data again.
 * @module components/boxes/boxes-dialog-tracks
 */

import { ApiError, api, codeText, errorText } from "../../shell/api.js";
import { openDialog } from "../../shell/dialog.js";
import { el } from "../../shell/dom.js";
import { formatNumber } from "../../shell/format.js";
import { t } from "../../shell/i18n.js";
import { pollJob } from "../../shell/poll.js";
import { showToast } from "../../shell/toast.js";
import { newClassesText } from "../import-preview.js";
import { createMappingTable } from "../labeled-mapping.js";
import { reasonText } from "./boxes-dialog-parts.js";
import { openSource } from "./boxes-dialog-source.js";

/**
 * Build the request of the preview or of the apply of a file of tracks.
 * @param {{path: string, confirmed?: boolean, type?: string}} state - the source and its settings.
 * @returns {{path: string, confirmed: boolean, type: string}} the fields both requests have.
 */
function tracksBody(state) {
  return { path: state.path, confirmed: Boolean(state.confirmed), type: state.type ?? "detection" };
}

/**
 * Read the preview of a file of tracks from the server.
 * @param {string} projectId - the project.
 * @param {Object} state - the source and its settings.
 * @returns {Promise<Object>} the preview as the API gives it.
 * @throws {ApiError} when the server refuses the source.
 */
export function requestTracksPreview(projectId, state) {
  return api(`/api/projects/${projectId}/labeled-import/tracks/preview`, { method: "POST", body: tracksBody(state), quiet: true });
}

/**
 * Write the notes about what the file holds besides the boxes that get a class.
 * @param {Object} data - the preview.
 * @returns {HTMLElement[]} the notes (each only when it applies).
 */
function notes(data) {
  const found = [];
  if (data.held > 0) {
    found.push(el("p", { class: "muted", role: "status", text: t("ui.tracksimport.held", { count: data.held }) }));
  }
  if (data.replaced > 0) {
    found.push(el("p", { class: "report-note", role: "status", text: t("ui.tracksimport.replaced", { count: data.replaced }) }));
  }
  const refused = Object.entries(data.refused ?? {}).filter(([, count]) => count > 0);
  if (refused.length > 0) {
    found.push(el("p", { class: "report-note", role: "status", text: t("ui.tracksimport.refused", { reasons: refused.map(([reason, count]) => reasonText(reason, count)).join(", ") }) }));
  }
  return found;
}

/**
 * Write the live summary of what the choices will do.
 * @param {Object} s - the state of the dialog.
 */
function paintSummary(s) {
  const sum = s.table.summary();
  s.summary.textContent = t("ui.boximport.summary", { labelled: formatNumber(sum.labelled), ignored: formatNumber(sum.ignored) }) + newClassesText(sum.created);
}

/**
 * Say what the import did, in one line.
 * @param {Object} result - the answer of the server.
 * @returns {string} the line: the video, the boxes, the frames and the tracks, then the ones left out.
 */
export function resultText(result) {
  const frames = result.frames.set + result.frames.replaced + result.frames.same;
  let line = t("ui.tracksimport.done", { name: result.video.name, boxes: result.boxes, frames, tracks: result.tracks });
  if (result.skipped > 0) {
    line += ` ${t("ui.tracksimport.done_skipped", { count: result.skipped })}`;
  }
  if (result.failed > 0) {
    line += ` ${t("ui.tracksimport.done_failed", { count: result.failed })}`;
  }
  return line;
}

/**
 * Say how the job of the import ended: the result line when it is done, the reason when it failed; the page reads its
 * data again unless it failed (a cancelled import keeps the frames it wrote).
 * @param {Object|null} ended - the job as it ended, or null when the poll stopped.
 * @param {Function|null} onTracks - called with the result.
 */
export function finishJob(ended, onTracks) {
  if (ended === null) {
    return;
  }
  if (ended.state === "failed") {
    showToast(codeText(ended.error_code, ended.error_params ?? {}), { kind: "error", plain: true });
    return;
  }
  const result = ended.result ?? null;
  if (ended.state === "done" && result !== null) {
    showToast(resultText(result));
  }
  if (result !== null) {
    onTracks?.(result);
  }
}

/**
 * Send the choices and queue the job that sets the boxes on the frames.
 * @param {Object} s - the state of the dialog.
 * @returns {Promise<boolean|undefined>} false (keeps the dialog open) when the API refused.
 */
async function apply(s) {
  s.failure.textContent = "";
  const button = s.handle.element.querySelector(".dialog-foot .btn-primary");
  const label = button.textContent;
  button.textContent = t("ui.labeled.starting");
  try {
    const job = await api(`/api/projects/${s.project.id}/labeled-import/tracks`, {
      method: "POST",
      body: { ...tracksBody(s.state), choices: s.table.choices(), all_listed: true },
      quiet: true,
    });
    showToast(t("ui.tracksimport.queued", { name: s.data.video.name }));
    pollJob(job.id, () => undefined, new AbortController().signal).catch(() => null).then((ended) => finishJob(ended, s.onTracks));
    return undefined;
  } catch (error) {
    button.textContent = label;
    if (!(error instanceof ApiError)) {
      throw error;
    }
    s.failure.textContent = errorText(error);
    return false;
  }
}

/**
 * Open the second dialog: the video, what the file holds, the table of names and the apply.
 * @param {{id: string, name: string, type: string, classes?: Array}} project - the project.
 * @param {Object} state - the source and its settings.
 * @param {Object} data - the preview.
 * @param {Function} onStarted - called by the first dialog when it is shown again (Back).
 * @param {Array<{name: string}>} tasks - the tasks of the project.
 * @param {Function|null} onTracks - called with the result after the job of the import ended.
 */
export function openTracksPreview(project, state, data, onStarted, tasks, onTracks) {
  const s = { project, state, onTracks, data };
  s.failure = el("p", { class: "field-error", role: "alert" });
  s.summary = el("p", { class: "labeled-summary", role: "status" });
  s.table = createMappingTable({ classes: project.classes ?? [], onChange: () => paintSummary(s), boxes: true, unit: "boxes", images: false });
  const facts = t("ui.tracksimport.facts", { name: data.video.name, frames: data.video.frames, tracks: data.tracks, boxes: data.boxes });
  const body = el("div", { class: "form labeled" }, el("p", { class: "labeled-facts", text: facts }), ...notes(data), s.table.element, s.summary, s.failure);
  const closed = new AbortController();  // the language is followed while the dialog is open
  s.handle = openDialog({
    onClose: () => closed.abort(),
    title: t("ui.tracksimport.preview_title"),
    body,
    closeButton: false,
    actions: [
      { label: t("ui.labeled.back"), kind: "secondary", start: true, onClick: () => window.setTimeout(() => openSource("boxes", project, onStarted, state, tasks, onTracks), 0) },
      { label: t("ui.labeled.apply"), kind: "primary", onClick: () => apply(s) },
    ],
  });
  s.handle.element.classList.add("dialog-wide");
  s.handle.element.querySelector(".dialog-foot .btn-primary").disabled = data.boxes === 0;
  s.table.setGroups(data.names.map((item) => ({ name: item.name, label: item.name, boxes: item.boxes, suggestion: item.suggestion })));
  document.addEventListener("cl:language", () => s.table.refresh(), { signal: closed.signal });
}
