/**
 * The way out when the current version has not seen the images added after it: ask it to suggest for them. Overview,
 * Label and Models > Train offer the same action with the same words.
 * @module components/suggest-new
 */

import { api } from "../shell/api.js";
import { el } from "../shell/dom.js";
import { formatNumber } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { icon } from "../shell/icons.js";
import { showToast } from "../shell/toast.js";
import { answersImages } from "./version-card.js";

/**
 * Find the current version and how many images wait for a suggestion from it.
 * @param {string} base - the route of the type, `/api/projects/{id}/types/{type}`.
 * @param {{models: Object[], current: number|null}} info - the version cards and the current number.
 * @returns {Promise<{model: number, count: number}|null>} null when no version is current, it cannot answer images or
 *   no image waits (an image whose suggestion a person rejected does not: the version already answered it).
 */
export async function readUnseen(base, info) {
  const answering = (info?.models ?? []).find((card) => card.number === info.current);
  if (!answering || !answersImages(answering)) {
    return null;
  }
  try {
    const count = (await api(`${base}/labels/summary`, { quiet: true })).suggestions?.unseen ?? 0;
    return count > 0 ? { model: answering.number, count } : null;
  } catch {
    return null;
  }
}

/**
 * Word the action: how many images it suggests for.
 * @param {number} count - the images that wait for a suggestion.
 * @returns {string} for example "Suggest on the 5 new images".
 */
export function suggestWords(count) {
  return t("ui.next.suggest.action", { count, shown: formatNumber(count) });
}

/**
 * Build the button that asks the current version to suggest for the images it has not seen.
 * @param {{model: number, count: number, running?: boolean}} suggest - the current version, how many images wait for
 *   a suggestion and whether one is being made (the button is off and says so).
 * @param {Function} onSuggest - called with the version number.
 * @returns {HTMLElement} the button.
 */
export function suggestButton({ model, count, running = false }, onSuggest) {
  const words = running ? t("ui.models.predict.working") : suggestWords(count);
  return el("button", { type: "button", class: "btn btn-secondary", disabled: running, onclick: () => onSuggest(model) }, icon("sparkle"), words);
}

/**
 * Ask the current version to suggest for the images it has not seen, and say at once that it started.
 * @param {string} base - the route of the type.
 * @param {number} model - the current version.
 * @returns {Promise<void>} resolves when the server accepted the job (a refusal is shown by the request).
 */
export async function suggestOnNew(base, model) {
  await api(`${base}/predict`, { method: "POST", body: { model, device: "auto" } });
  showToast(t("ui.next.suggest.started"), { kind: "ok" });
}

/**
 * Read the options a toast needs to offer the suggestion when the current version has not seen some images.
 * @param {string} base - the route of the type.
 * @returns {Promise<{actionLabel?: string, onAction?: Function}>} the action of the toast, empty when none is needed.
 */
export async function suggestAction(base) {
  let unseen = null;
  try {
    unseen = await readUnseen(base, await api(`${base}/models`, { quiet: true }));
  } catch {
    return {};
  }
  return unseen ? { actionLabel: suggestWords(unseen.count), onAction: () => suggestOnNew(base, unseen.model).catch(() => undefined) } : {};
}
