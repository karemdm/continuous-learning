/**
 * Models > Runs: removing runs, always after a confirmation. The runs whose version was deleted keep their row (what
 * they learned from and when), but their measure went with the version: a button under the list removes them. A
 * cancelled or failed run is deleted with everything that is its own (working files and checkpoint, its log, its row
 * in Activity): one from its card, or all of them from a button under the list. Downloaded weights, embeddings,
 * thumbnails and versions stay.
 * @module components/run-clear
 */

import { api, errorText } from "../shell/api.js";
import { openDialog } from "../shell/dialog.js";
import { el } from "../shell/dom.js";
import { t } from "../shell/i18n.js";
import { icon } from "../shell/icons.js";
import { cancelJob } from "../shell/poll.js";

const STOP_READS = 30;  // reads of a canceled job, one a second, before the dialog says it is still stopping
const STOP_WAIT = 1000;  // ms between two reads

/**
 * Tell whether the version a run made was deleted since.
 * @param {Object} run - a run (`model`, `model_exists`).
 * @returns {boolean} true for a run that made a version that is gone.
 */
export function versionGone(run) {
  return Boolean(run.model) && run.model_exists === false;
}

/**
 * Tell whether a run can be deleted: it was cancelled or failed, so it made no version.
 * @param {Object} run - a run (`state`).
 * @returns {boolean} true for a cancelled or failed run.
 */
export function isStopped(run) {
  return run.state === "cancelled" || run.state === "failed";
}

/**
 * Send a removal, then read the list again.
 * @param {string} path - the path to DELETE.
 * @param {HTMLElement} error - where a refusal is written.
 * @param {Function} done - called after the runs were removed.
 * @returns {Promise<false|undefined>} false keeps the dialog open after a refusal.
 */
async function remove(path, error, done) {
  try {
    await api(path, { method: "DELETE", quiet: true });
  } catch (cause) {
    error.textContent = errorText(cause);
    return false;
  }
  done();
  return undefined;
}

/**
 * Open the confirmation of a removal: what goes, what stays, and the button that removes.
 * @param {string} title - the title.
 * @param {Array<string>} lines - the paragraphs.
 * @param {string} label - the button that removes.
 * @param {string} path - the path to DELETE.
 * @param {Function} done - called after the runs were removed.
 */
function ask(title, lines, label, path, done) {
  const error = el("p", { class: "field-error", role: "alert" });
  const body = el("div", {}, ...lines.map((text) => el("p", { text })), error);
  openDialog({ title, body, actions: [{ label, kind: "danger", onClick: () => remove(path, error, done) }] });
}

/**
 * Wait until a job that was asked to stop has ended.
 * @param {string} job - the job id.
 * @returns {Promise<string|null>} the state it ended in, or null when it still runs after the reads.
 */
async function endedState(job) {
  for (let read = 0; read < STOP_READS; read += 1) {
    const { state } = await api(`/api/jobs/${encodeURIComponent(job)}`, { quiet: true });
    if (!["queued", "running"].includes(state)) {
      return state;
    }
    await new Promise((resolve) => window.setTimeout(resolve, STOP_WAIT));
  }
  return null;
}

/**
 * Cancel a learning: stop its job, wait until it ended, then delete its run.
 * @param {string} base - the path of the type.
 * @param {string} job - the job id.
 * @param {HTMLElement} error - where a refusal is written.
 * @param {Function} done - called after the run was deleted.
 * @param {Function} begin - called before the job is stopped.
 * @returns {Promise<false|undefined>} false keeps the dialog open when the learning did not end as canceled.
 */
async function cancelAndRemove(base, job, error, done, begin) {
  begin();
  try {
    await cancelJob(job);
    const state = await endedState(job);
    if (state !== "cancelled") {
      error.textContent = t(state === null ? "ui.models.run.cancel_slow" : "ui.models.run.cancel_late");
      return false;
    }
  } catch (cause) {
    error.textContent = errorText(cause);
    return false;
  }
  return remove(`${base}/runs/${encodeURIComponent(job)}`, error, done);
}

/**
 * Open the confirmation of Cancel for a running learning: it stops now and its run is deleted, unlike Pause.
 * @param {string} base - the path of the type (`/api/projects/<id>/types/<type>`).
 * @param {string} job - the job id of the learning.
 * @param {Function} done - called after the run was deleted.
 * @param {Function} [begin] - called when the person confirms, before the job is stopped.
 */
export function askCancelLearning(base, job, done, begin = () => undefined) {
  const error = el("p", { class: "field-error", role: "alert" });
  const body = el("div", {}, el("p", { text: t("ui.models.run.cancel_goes") }), el("p", { text: t("ui.models.runs.delete_stays") }), error);
  openDialog({ title: t("ui.models.run.cancel_title"), body, actions: [{ label: t("ui.models.run.cancel_confirm"), kind: "danger", onClick: () => cancelAndRemove(base, job, error, done, begin) }] });
}

/**
 * Build the button that removes the runs of deleted versions, or nothing when no run shown lost its version.
 * @param {string} base - the path of the type (`/api/projects/<id>/types/<type>`).
 * @param {Array<Object>} runs - the runs shown.
 * @param {Function} done - called after the runs were removed (to read the list again).
 * @returns {HTMLElement|null} the button, or null.
 */
export function clearDeletedButton(base, runs, done) {
  const count = runs.filter(versionGone).length;
  if (count === 0) {
    return null;
  }
  const onclick = () => ask(t("ui.models.runs.clear_deleted_title"), [t("ui.models.runs.clear_deleted_what", { count })], t("ui.models.runs.clear_deleted_confirm"), `${base}/runs/deleted`, done);
  return el("button", { type: "button", class: "btn btn-secondary btn-sm", text: t("ui.models.runs.clear_deleted", { count }), onclick });
}

/**
 * Build the button that deletes every cancelled or failed run, or nothing when no run shown is one.
 * @param {string} base - the path of the type.
 * @param {Array<Object>} runs - the runs shown.
 * @param {Function} done - called after the runs were deleted.
 * @returns {HTMLElement|null} the button, or null.
 */
export function deleteStoppedButton(base, runs, done) {
  const stopped = runs.filter(isStopped);
  const count = stopped.length;
  if (count === 0) {
    return null;
  }
  const lines = [t("ui.models.runs.delete_stopped_goes", { count }), t("ui.models.runs.delete_stays")];
  const onclick = () => ask(t("ui.models.runs.delete_stopped_title"), lines, t("ui.models.runs.delete_stopped_confirm"), `${base}/runs/stopped`, done);
  return el("button", { type: "button", class: "btn btn-secondary btn-sm", text: t("ui.models.runs.delete_stopped", { count }), onclick });
}

/**
 * Build the Delete button of the card of a cancelled or failed run, or nothing for any other run.
 * @param {string} base - the path of the type.
 * @param {Object} run - the run (`job`, `state`).
 * @param {string} name - the name of the run, for example "#3".
 * @param {Function} done - called after the run was deleted.
 * @returns {HTMLElement|null} the button, or null.
 */
export function deleteRunButton(base, run, name, done) {
  if (!isStopped(run)) {
    return null;
  }
  const lines = [t("ui.models.runs.delete_goes"), t("ui.models.runs.delete_stays")];
  const onclick = () => ask(t("ui.models.runs.delete_title", { name }), lines, t("ui.models.runs.delete_confirm"), `${base}/runs/${encodeURIComponent(run.job)}`, done);
  return el("button", { type: "button", class: "btn btn-secondary btn-sm", onclick }, icon("trash"), el("span", { text: t("ui.models.runs.delete") }));
}
