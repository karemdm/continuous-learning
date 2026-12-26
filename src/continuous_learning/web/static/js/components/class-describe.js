/**
 * The dialog of Settings > Classes that writes the optional description of a class: what it covers and how to tell
 * it from the others, so every person labels the same way. Label shows it as the tooltip of the class. An empty text
 * removes the description.
 * @module components/class-describe
 */

import { ApiError, api, errorText, report } from "../shell/api.js";
import { openDialog } from "../shell/dialog.js";
import { el } from "../shell/dom.js";
import { t } from "../shell/i18n.js";
import { makeField } from "./project-dialogs.js";

/** The longest description the API keeps. */
export const DESCRIPTION_MAX = 300;

/**
 * Open the dialog and save the description the person writes.
 * @param {string} base - the URL of the classes of the type (`.../types/{type}/classes`).
 * @param {{id: string, name: string, description?: string}} item - the class.
 * @param {Function} onSaved - called with the class as the API saved it.
 * @returns {{element: HTMLDialogElement, close: Function}} the dialog.
 */
export function describeClass(base, item, onSaved) {
  const field = makeField({ id: "class-description", label: t("ui.class.description_label"), value: item.description ?? "", multiline: true });
  field.input.maxLength = DESCRIPTION_MAX;
  const left = el("p", { class: "muted field-hint", "aria-live": "polite" });
  field.input.addEventListener("input", () => showLeft(left, field.input));
  showLeft(left, field.input);
  const body = el("div", { class: "class-describe" }, el("p", { class: "muted", text: t("ui.class.description_intro") }), field.row, left);
  return openDialog({
    title: t("ui.class.description_title", { name: item.name }),
    body,
    initialFocus: "#class-description",
    actions: [{ label: t("ui.class.description_save"), kind: "primary", onClick: () => save(base, item, field, onSaved) }],
  });
}

/**
 * Say how many characters the description can still take.
 * @param {HTMLElement} left - the line under the field.
 * @param {HTMLTextAreaElement} input - the field.
 */
function showLeft(left, input) {
  left.textContent = t("ui.class.description_left", { count: DESCRIPTION_MAX - input.value.length });
}

/**
 * Send the description; a refusal is written under the field and keeps the dialog open.
 * @param {string} base - the URL of the classes of the type.
 * @param {{id: string}} item - the class.
 * @param {{input: HTMLTextAreaElement, error: HTMLElement}} field - the field.
 * @param {Function} onSaved - called with the class as saved.
 * @returns {Promise<boolean|undefined>} false when refused (the dialog stays open).
 */
async function save(base, item, field, onSaved) {
  try {
    onSaved(await api(`${base}/${item.id}`, { method: "PATCH", quiet: true, body: { description: field.input.value } }));
    return undefined;
  } catch (error) {
    if (!(error instanceof ApiError)) {
      throw error;
    }
    if (error.code !== "text_too_long") {
      report(error);
    }
    field.error.textContent = errorText(error);
    field.input.setAttribute("aria-invalid", "true");
    return false;
  }
}
