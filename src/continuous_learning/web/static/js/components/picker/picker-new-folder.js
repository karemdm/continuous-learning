/**
 * New folder, in the picker of an export folder: a name, Create and Cancel. `POST /api/browse/folder` makes the
 * folder in the folder shown, and the picker opens it. Enter creates, Esc closes the form only.
 * @module components/picker/picker-new-folder
 */

import { api, errorText } from "../../shell/api.js";
import { el } from "../../shell/dom.js";
import { icon } from "../../shell/icons.js";
import { t } from "../../shell/i18n.js";

/**
 * Build the New folder button and its hidden form.
 * @param {Object} s - the state of the picker; `s.go(path)` opens a folder.
 * @returns {{button: HTMLButtonElement, form: HTMLElement}} the button (for the bar) and the form (under it).
 */
export function createNewFolder(s) {
  s.make = el("button", { type: "button", class: "btn btn-secondary btn-sm", id: `${s.id}-new`, hidden: !s.create, "aria-expanded": "false", "aria-controls": `${s.id}-new-form`, onclick: () => openNewFolder(s) }, icon("plus"), el("span", { text: t("ui.browse.new_folder") }));
  s.name = el("input", { class: "input", id: `${s.id}-new-name`, type: "text", autocomplete: "off", spellcheck: "false", maxlength: "255", "aria-describedby": `${s.id}-new-error` });
  s.nameError = el("p", { class: "field-error", id: `${s.id}-new-error`, role: "alert" });
  s.name.addEventListener("keydown", (event) => newFolderKey(s, event));
  const create = el("button", { type: "button", class: "btn btn-primary btn-sm", text: t("ui.browse.create"), onclick: () => makeFolder(s) });
  const cancel = el("button", { type: "button", class: "btn btn-secondary btn-sm", text: t("ui.browse.cancel"), onclick: () => closeNewFolder(s, true) });
  s.form = el("div", { class: "path-new", id: `${s.id}-new-form`, hidden: true }, el("label", { class: "field-label", for: s.name.id, text: t("ui.browse.new_name") }), el("div", { class: "input-row" }, s.name, cancel, create), s.nameError);
  return { button: s.make, form: s.form };
}

/**
 * Enter makes the folder and Esc closes the form, without closing the picker.
 * @param {Object} s - the state of the picker.
 * @param {KeyboardEvent} event - the key.
 */
function newFolderKey(s, event) {
  if (event.key !== "Enter" && event.key !== "Escape") {
    return;
  }
  event.preventDefault();
  event.stopPropagation();
  if (event.key === "Enter") {
    makeFolder(s);
  } else {
    closeNewFolder(s, true);
  }
}

/**
 * Show the form, empty, with the focus in the name.
 * @param {Object} s - the state of the picker.
 */
function openNewFolder(s) {
  s.form.hidden = false;
  s.make.setAttribute("aria-expanded", "true");
  s.name.value = "";
  s.nameError.textContent = "";
  s.name.removeAttribute("aria-invalid");
  s.name.focus();
}

/**
 * Hide the form.
 * @param {Object} s - the state of the picker.
 * @param {boolean} refocus - put the focus back on New folder.
 */
export function closeNewFolder(s, refocus) {
  s.form.hidden = true;
  s.make.setAttribute("aria-expanded", "false");
  if (refocus) {
    s.make.focus();
  }
}

/**
 * Make the folder in the folder shown and open it; a refusal is written under the name.
 * @param {Object} s - the state of the picker.
 */
async function makeFolder(s) {
  const name = s.name.value.trim();
  if (name === "") {
    s.nameError.textContent = t("ui.browse.new_name_empty");
    s.name.setAttribute("aria-invalid", "true");
    s.name.focus();
    return;
  }
  try {
    const made = await api("/api/browse/folder", { method: "POST", body: { parent: s.data.path, name }, quiet: true });
    closeNewFolder(s, false);
    await s.go(made.path);
    s.note.textContent = t("ui.browse.created", { name });
    s.choose.focus();
  } catch (failure) {
    s.nameError.textContent = errorText(failure);
    s.name.setAttribute("aria-invalid", "true");
    s.name.focus();
  }
}
