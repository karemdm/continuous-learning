/**
 * The flag row of one image, shared by the viewer of Data and the Info tab of Label: with the image flagged, what
 * the flag says (the note) and Unflag; else the box of an optional one-line note and Flag. In Label
 * the flag is a yes/no mark with no note (the Notes tab holds the text). The page gives the save, so
 * each one writes the change into the images it shows. A flag never changes what a model learns.
 * @module components/flag-row
 */

import { el } from "../shell/dom.js";
import { t } from "../shell/i18n.js";
import { icon } from "../shell/icons.js";
import { FLAG_NOTE_MAX, flagTitle } from "./image-flags.js";

/**
 * Make the box of the note: one line, at most `FLAG_NOTE_MAX` characters; Enter runs `onEnter`.
 * @param {string} id - the id of the box.
 * @param {Function} onEnter - what Enter does.
 * @returns {HTMLInputElement} the box.
 */
export function noteInput(id, onEnter) {
  const input = el("input", { type: "text", class: "input flag-note", id, maxlength: String(FLAG_NOTE_MAX), autocomplete: "off", placeholder: t("ui.flags.note_placeholder") });
  input.addEventListener("keydown", (event) => {
    if (event.key === "Enter") {
      event.preventDefault();
      onEnter();
    }
  });
  return input;
}

/**
 * Make the flag row of one image.
 * @param {Object} options - how it works.
 * @param {string} options.id - the id of the note box.
 * @param {Function} options.save - `save(change, failure)` with `{kind: "add"|"remove", ids, note?}` and the element
 *   of the reason; resolves to true when saved.
 * @param {Function} [options.describe] - gives the text of a flag (by default "Flagged: note").
 * @param {boolean} [options.withNote=true] - offer the box of a note; false: Flag alone.
 * @param {string} [options.hint] - the translation key of the tooltip of Flag and Unflag (a shortcut that does it).
 * @returns {{element: HTMLElement, show: Function, focus: Function, refresh: Function}} the row; `show(image)` draws
 *   the flag of an image (the typed note stays while the same image is shown again), `focus()` puts the focus on
 *   the note box, or on Unflag when the image is flagged, and `refresh()` writes the texts again (language).
 */
export function createFlagRow({ id, save, describe = flagTitle, withNote = true, hint = "" }) {
  const v = { image: null, describe, withNote, hint };
  v.state = el("p", { class: "lightbox-flag-state", role: "status" });
  v.failure = el("p", { class: "field-error", role: "alert" });
  v.input = noteInput(id, () => v.flag.click());
  v.label = el("label", { class: "field-label", for: id });
  v.flagText = el("span");
  v.flag = el("button", { type: "button", class: "btn btn-secondary btn-sm flag-add" }, icon("flag"), v.flagText);
  v.unflag = el("button", { type: "button", class: "btn btn-secondary btn-sm flag-remove" });
  v.flag.addEventListener("click", () => save({ kind: "add", ids: [v.image.id], note: v.input.value }, v.failure).then(() => paintFlagRow(v, true)));
  v.unflag.addEventListener("click", () => save({ kind: "remove", ids: [v.image.id] }, v.failure).then(() => paintFlagRow(v, true)));
  v.add = el("div", { class: "lightbox-flag-add" }, ...(withNote ? [v.label, v.input] : []), v.flag);
  v.element = el("section", { class: "lightbox-flag", "aria-label": t("ui.flags.title") }, v.state, v.add, v.unflag, v.failure);
  return {
    element: v.element,
    show: (image) => showFlagRow(v, image),
    focus: () => entry(v).focus(),
    refresh: () => retextFlagRow(v),
  };
}

/**
 * Write the texts of the row again after a change of the language.
 * @param {Object} v - the row (its image and parts).
 */
function retextFlagRow(v) {
  v.element.setAttribute("aria-label", t("ui.flags.title"));
  paintFlagRow(v);
}

/**
 * Show the flag of an image; another image gets an empty note box and no old error.
 * @param {Object} v - the row (its image and parts).
 * @param {Object|null} image - the image shown.
 */
function showFlagRow(v, image) {
  if (image?.id !== v.image?.id) {
    v.failure.textContent = "";
    v.input.value = "";
  }
  v.image = image;
  paintFlagRow(v);
}

/**
 * Draw the flag row for its image, in the language on screen.
 * @param {Object} v - the row (its image and parts).
 * @param {boolean} [refocus=false] - give the focus to the control that took the place of the one pressed, unless
 *   the screen moved it elsewhere meanwhile ("Check labels" gives it back to the next image).
 */
function paintFlagRow(v, refocus = false) {
  const flag = v.image?.flag ?? null;
  v.label.textContent = t("ui.flags.note_label");
  v.input.placeholder = t("ui.flags.note_placeholder");
  v.flagText.textContent = t("ui.flags.flag");
  v.unflag.textContent = t("ui.flags.unflag");
  v.flag.title = v.hint ? t(v.hint) : "";
  v.unflag.title = v.flag.title;
  v.state.hidden = !flag;
  v.state.replaceChildren(...(flag ? [icon("flag"), el("span", { text: v.describe(flag) })] : []));
  v.add.hidden = Boolean(flag) || !v.image;
  v.unflag.hidden = !flag;
  if (refocus && (v.element.contains(document.activeElement) || document.activeElement === document.body)) {
    entry(v).focus();
  }
}

/**
 * Give the control the focus goes to: Unflag on a flagged image, else the note box, or Flag with no note box.
 * @param {Object} v - the state of the row.
 * @returns {HTMLElement} the control.
 */
function entry(v) {
  if (v.image?.flag) {
    return v.unflag;
  }
  return v.withNote ? v.input : v.flag;
}
