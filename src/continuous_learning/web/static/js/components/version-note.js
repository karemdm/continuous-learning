/**
 * The note of a version in Models > Versions: a short text a person keeps on it ("baseline", "after the cracks
 * were labelled again"), shown under the title of its card and in the table, with a button that edits it. The card
 * itself never changes; the note is kept apart (`PUT .../models/{number}/note`) and an empty text removes it.
 * @module components/version-note
 */

import { ApiError, api, errorText, report } from "../shell/api.js";
import { openDialog } from "../shell/dialog.js";
import { el } from "../shell/dom.js";
import { t } from "../shell/i18n.js";
import { icon } from "../shell/icons.js";
import { makeField } from "./project-dialogs.js";

/** The longest note the API keeps. */
export const NOTE_MAX = 300;

/**
 * Read the notes of the versions of a project.
 * @param {string} projectId - the project.
 * @returns {Promise<Map<number, string>>} the note of each version that has one (empty when they cannot be read).
 */
export async function readNotes(projectId) {
  try {
    const answer = await api(`/api/projects/${projectId}/version-history`, { quiet: true });
    return new Map(Object.entries(answer.notes).map(([number, note]) => [Number(number), note]));
  } catch (error) {
    if (!(error instanceof ApiError)) {
      throw error;
    }
    return new Map();
  }
}

/**
 * Build the line of the note under the title of a card: the note (or that there is none) and the edit button.
 * @param {number} number - the version.
 * @param {string|undefined} note - its note.
 * @param {Function} onEdit - opens the dialog.
 * @returns {HTMLElement} the line.
 */
export function noteLine(number, note, onEdit) {
  const label = t(note ? "ui.models.note.edit" : "ui.models.note.add", { model: number });
  return el(
    "div",
    { class: "version-note" },
    el("p", { class: note ? "version-note-text" : "muted", text: note || t("ui.models.note.none") }),
    el("button", { type: "button", class: "btn btn-ghost btn-sm", "aria-label": label, title: label, onclick: onEdit }, icon("edit"), el("span", { text: t(note ? "ui.models.note.edit_short" : "ui.models.note.add_short") })),
  );
}

/**
 * Open the dialog that writes the note of a version.
 * @param {string} base - the URL of the type (`/api/projects/{id}/types/{type}`).
 * @param {number} number - the version.
 * @param {string|undefined} note - its note now.
 * @param {Function} onSaved - called with the note kept ("" when removed).
 * @returns {{element: HTMLDialogElement, close: Function}} the dialog.
 */
export function editNote(base, number, note, onSaved) {
  const field = makeField({ id: "version-note", label: t("ui.models.note.label"), value: note ?? "", multiline: true });
  field.input.maxLength = NOTE_MAX;
  const body = el("div", {}, el("p", { class: "muted", text: t("ui.models.note.intro") }), field.row);
  return openDialog({
    title: t("ui.models.note.title", { model: number }),
    body,
    initialFocus: "#version-note",
    actions: [{ label: t("ui.models.note.save"), kind: "primary", onClick: () => save(base, number, field, onSaved) }],
  });
}

/**
 * Send the note; a refusal is written under the field and keeps the dialog open.
 * @param {string} base - the URL of the type.
 * @param {number} number - the version.
 * @param {{input: HTMLTextAreaElement, error: HTMLElement}} field - the field.
 * @param {Function} onSaved - called with the note kept.
 * @returns {Promise<boolean|undefined>} false when refused (the dialog stays open).
 */
async function save(base, number, field, onSaved) {
  try {
    const saved = await api(`${base}/models/${number}/note`, { method: "PUT", quiet: true, body: { note: field.input.value } });
    onSaved(saved.note);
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
