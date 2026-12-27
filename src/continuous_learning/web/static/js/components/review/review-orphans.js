/**
 * The suggestions whose version no longer exists (`suggestions.orphaned` of the summary): the line of the model in
 * "Suggestions to review" says so and offers **Clear suggestions**, which asks first and then removes the pending
 * suggestions of the type (`POST .../suggestions/clear`). Labels never change.
 * @module components/review/review-orphans
 */

import { ApiError, api, errorText } from "../../shell/api.js";
import { openDialog } from "../../shell/dialog.js";
import { el } from "../../shell/dom.js";
import { formatNumber } from "../../shell/format.js";
import { t } from "../../shell/i18n.js";
import { icon } from "../../shell/icons.js";
import { showToast } from "../../shell/toast.js";

/**
 * Build the content of the line of the model for suggestions whose version no longer exists.
 * @param {Function|null} onClear - called with the number of images to review when the person presses Clear
 *   suggestions; without it the line only says where the suggestions come from.
 * @param {number} count - the images with a pending suggestion.
 * @returns {HTMLElement[]} the icon, the text and the button.
 */
export function orphanParts(onClear, count) {
  return [
    el("span", { class: "review-source-icon", "aria-hidden": "true" }, icon("warning")),
    el("span", { class: "review-source-text", text: t("ui.review.orphaned.text"), title: t("ui.review.orphaned.text") }),
    onClear ? el("button", { type: "button", class: "btn btn-secondary btn-sm review-clear", onclick: () => onClear(count) }, t("ui.review.orphaned.clear")) : null,
  ].filter(Boolean);
}

/**
 * Ask before removing the pending suggestions of a type whose version no longer exists, then remove them.
 * @param {string} base - the path of the annotation type (`/api/projects/{id}/types/{type}`).
 * @param {number} count - the images with a pending suggestion, for the question.
 * @param {Function} after - called (and awaited) once they are removed, to read the list and the counts again.
 * @returns {Object} the dialog.
 */
export function clearOrphans(base, count, after) {
  const error = el("p", { class: "field-error", role: "alert" });
  const body = el("div", { class: "form" }, el("p", { text: t("ui.review.orphaned.body", { count, n: formatNumber(count) }) }), error);
  return openDialog({
    title: t("ui.review.orphaned.title"),
    body,
    actions: [{ label: t("ui.review.orphaned.clear"), kind: "danger", onClick: () => sendClear(base, error, after) }],
  });
}

/**
 * Send the removal and say how it went.
 * @param {string} base - the path of the annotation type.
 * @param {HTMLElement} error - where a refusal is written (the dialog stays open).
 * @param {Function} after - called once the suggestions are removed.
 * @returns {Promise<boolean|undefined>} false when the API refused (the dialog stays open).
 */
async function sendClear(base, error, after) {
  error.textContent = "";
  let answer;
  try {
    answer = await api(`${base}/suggestions/clear`, { method: "POST", quiet: true });
  } catch (failure) {
    if (!(failure instanceof ApiError)) {
      throw failure;
    }
    error.textContent = errorText(failure);
    return false;
  }
  showToast(t("ui.review.orphaned.done", { count: answer.cleared, n: formatNumber(answer.cleared) }), { kind: "ok" });
  window.setTimeout(() => after(), 0);
  return undefined;
}
