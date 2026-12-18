/**
 * Models > Runs: the runs whose version was deleted keep their row (what they learned from and when), but their measure
 * went with the version. A button under the list removes them, after a confirmation.
 * @module components/run-clear
 */

import { api, errorText } from "../shell/api.js";
import { openDialog } from "../shell/dialog.js";
import { el } from "../shell/dom.js";
import { t } from "../shell/i18n.js";

/**
 * Tell whether the version a run made was deleted since.
 * @param {Object} run - a run (`model`, `model_exists`).
 * @returns {boolean} true for a run that made a version that is gone.
 */
export function versionGone(run) {
  return Boolean(run.model) && run.model_exists === false;
}

/**
 * Remove the runs of deleted versions, then read the list again.
 * @param {string} base - the path of the type (`/api/projects/<id>/types/<type>`).
 * @param {HTMLElement} error - where a refusal is written.
 * @param {Function} done - called after the runs were removed.
 * @returns {Promise<false|undefined>} false keeps the dialog open after a refusal.
 */
async function clearRuns(base, error, done) {
  try {
    await api(`${base}/runs/deleted`, { method: "DELETE", quiet: true });
  } catch (cause) {
    error.textContent = errorText(cause);
    return false;
  }
  done();
  return undefined;
}

/**
 * Build the button that removes the runs of deleted versions, or nothing when no run shown lost its version.
 * @param {string} base - the path of the type.
 * @param {Array<Object>} runs - the runs shown.
 * @param {Function} done - called after the runs were removed (to read the list again).
 * @returns {HTMLElement|null} the button, or null.
 */
export function clearDeletedButton(base, runs, done) {
  const count = runs.filter(versionGone).length;
  if (count === 0) {
    return null;
  }
  return el("button", { type: "button", class: "btn btn-secondary btn-sm", text: t("ui.models.runs.clear_deleted", { count }), onclick: () => askClear(base, count, done) });
}

/**
 * Ask before removing the runs of deleted versions.
 * @param {string} base - the path of the type.
 * @param {number} count - the runs shown that lost their version.
 * @param {Function} done - called after the runs were removed.
 */
function askClear(base, count, done) {
  const error = el("p", { class: "field-error", role: "alert" });
  const body = el("div", {}, el("p", { text: t("ui.models.runs.clear_deleted_what", { count }) }), error);
  openDialog({ title: t("ui.models.runs.clear_deleted_title"), body, actions: [{ label: t("ui.models.runs.clear_deleted_confirm"), kind: "danger", onClick: () => clearRuns(base, error, done) }] });
}
