/**
 * Image flags and checks (`/api/projects/{id}/flags`, `.../types/{type}/marks`): the calls of the API, the badge on
 * a tile of a grid, the query of the filter and what a change does to the images already on screen. A flag is a
 * "look at this again" with an optional one-line note; "Checked" says a second look confirmed the label. Neither is
 * a label: they never change what a model learns or how it is measured.
 * @module components/image-flags
 */

import { ApiError, api, errorText } from "../shell/api.js";
import { el } from "../shell/dom.js";
import { t } from "../shell/i18n.js";
import { icon } from "../shell/icons.js";
import { showToast } from "../shell/toast.js";
import { sendInPieces } from "./selected-images.js";

/** The most characters of a note (the server says the same). */
export const FLAG_NOTE_MAX = 200;

/** No filter by flag, check or geometry issue. */
export const NO_MARKS = Object.freeze({ flagged: false, checked: null, issues: false, notes: false });

/**
 * Flag images, or change the note of images already flagged.
 * @param {string} projectId - the project id.
 * @param {string[]} ids - the images.
 * @param {string} note - the note as typed ("" for none).
 * @returns {Promise<string[]>} the ids flagged now or whose note changed.
 */
export async function addFlag(projectId, ids, note) {
  return sendInPieces(ids, async (piece) => (await api(`/api/projects/${projectId}/flags/add`, { method: "POST", body: { ids: piece, note }, quiet: true })).ids);
}

/**
 * Take the flag off images.
 * @param {string} projectId - the project id.
 * @param {string[]} ids - the images.
 * @returns {Promise<string[]>} the ids that had a flag.
 */
export async function removeFlag(projectId, ids) {
  return sendInPieces(ids, async (piece) => (await api(`/api/projects/${projectId}/flags/remove`, { method: "POST", body: { ids: piece }, quiet: true })).ids);
}

/**
 * Flag images with a note, or take their flag off, and tell the page what changed.
 * @param {string} projectId - the project id.
 * @param {{kind: string, ids: string[], note?: string}} change - `add` (with the note) or `remove`.
 * @param {HTMLElement|null} failure - where the reason goes when the API refuses (a toast when null).
 * @param {Function} onSaved - gets the change saved (with `remove`, only the ids that had a flag).
 * @returns {Promise<boolean>} true when the change was saved.
 */
export async function sendFlag(projectId, change, failure, onSaved) {
  try {
    const done = change.kind === "add" ? await addFlag(projectId, change.ids, change.note) : await removeFlag(projectId, change.ids);
    if (failure) {
      failure.textContent = "";
    }
    onSaved({ ...change, ids: change.kind === "add" ? change.ids : done });
    return true;
  } catch (error) {
    if (!(error instanceof ApiError)) {
      throw error;
    }
    if (failure) {
      failure.textContent = errorText(error);
    } else {
      showToast(errorText(error), { kind: "error" });
    }
    return false;
  }
}

/**
 * Count the flagged images and the labeled images of a type that are checked or not.
 * @param {string} projectId - the project id.
 * @param {string} type - the annotation type.
 * @param {string[]} [classIds=[]] - count only the images of these classes (the class filter on screen).
 * @param {Object<string, string>} [scope={}] - count only the images of a task or a job (`scopeQuery`).
 * @returns {Promise<{flagged: number, labeled: number, checked: number, not_checked: number}>} the counts.
 */
export async function readMarks(projectId, type, classIds = [], scope = {}) {
  const parts = [...Object.entries(scope), ...classIds.map((id) => ["class_id", id])];
  const query = parts.map(([name, value]) => `${name}=${encodeURIComponent(value)}`).join("&");
  return api(`/api/projects/${projectId}/types/${type}/marks${query ? `?${query}` : ""}`, { quiet: true });
}

/**
 * Give the query parameters of an image list for the marks chosen.
 * @param {{flagged: boolean, checked: boolean|null, issues?: boolean, notes?: boolean}} marks - only the flagged images, the checked
 *   ones (true), the not checked ones (false) or both (null), and only the images with a geometry issue or an open note.
 * @returns {Object<string, string>} `flagged`, `checked`, `geometry_issues` and `open_notes`, each only when it narrows the list.
 */
export function markQuery(marks) {
  return { ...(marks.flagged ? { flagged: "true" } : {}), ...(marks.checked === null ? {} : { checked: String(marks.checked) }), ...(marks.issues ? { geometry_issues: "true" } : {}), ...(marks.notes ? { open_notes: "true" } : {}) };
}

/**
 * Tell whether marks narrow the list.
 * @param {{flagged: boolean, checked: boolean|null, issues?: boolean, notes?: boolean}} marks - the marks chosen.
 * @returns {boolean} true when the flag, the check, the geometry issues or the open notes filter the list.
 */
export function marksChosen(marks) {
  return marks.flagged || marks.checked !== null || Boolean(marks.issues) || Boolean(marks.notes);
}

/**
 * Write a change of flags into images already read, so the screen shows it without asking the server again.
 * @param {Array<{id: string, flag?: Object|null}>} images - the images on screen.
 * @param {{kind: string, ids: string[], note?: string, at?: string}} change - `add` (with the note) or `remove`.
 * @returns {Array<Object>} the images whose flag changed.
 */
export function applyFlagChange(images, change) {
  const wanted = new Set(change.ids);
  const changed = [];
  for (const image of images) {
    if (!wanted.has(image.id)) {
      continue;
    }
    if (change.kind === "add") {
      image.flag = { note: change.note ?? "", at: image.flag?.at ?? change.at ?? new Date().toISOString() };
      changed.push(image);
    } else if (image.flag) {
      image.flag = null;
      changed.push(image);
    }
  }
  return changed;
}

/**
 * Give the tooltip of a flag: "Flagged", with the note when there is one.
 * @param {{note: string}} flag - the flag.
 * @returns {string} the text.
 */
export function flagTitle(flag) {
  return flag.note ? t("ui.flags.badge_note", { note: flag.note }) : t("ui.flags.badge");
}

/**
 * Draw the badge of the flag of an image on its tile (or take it away when it has none): a small flag in the
 * corner under the tags, the note in its tooltip.
 * @param {HTMLElement} cell - the tile.
 * @param {{flag?: {note: string}|null}} image - the image.
 */
export function paintTileFlag(cell, image) {
  cell.querySelector(":scope > .thumb-flag")?.remove();
  if (!image.flag) {
    return;
  }
  const title = flagTitle(image.flag);
  cell.append(el("span", { class: "thumb-flag", title, "aria-label": title, role: "img" }, icon("flag"), el("span", { class: "thumb-flag-text", text: t("ui.flags.badge") })));
}
