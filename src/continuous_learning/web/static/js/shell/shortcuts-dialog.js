/**
 * The dialog that lists every keyboard shortcut (the global ones and those of the page on screen). It is written
 * again when the language changes while it is open, so no text stays in the old language.
 * @module shell/shortcuts-dialog
 */

import { openDialog } from "./dialog.js";
import { hotkeysEnabled, listHotkeys } from "./hotkeys.js";
import { t } from "./i18n.js";

/**
 * Build the content of the dialog: the note when the shortcuts are off and the list of keys with their meaning.
 * @returns {HTMLElement} the body.
 */
function buildBody() {
  const body = document.createElement("div");
  if (!hotkeysEnabled()) {
    const note = document.createElement("p");
    note.className = "muted";
    note.textContent = t("ui.hotkeys.off");
    body.append(note);
  }
  const list = document.createElement("dl");
  list.className = "shortcuts";
  for (const item of listHotkeys()) {
    const key = document.createElement("dt");
    const cap = document.createElement("kbd");
    cap.textContent = item.label;
    key.append(cap);
    const meaning = document.createElement("dd");
    meaning.textContent = item.description;
    list.append(key, meaning);
  }
  body.append(list);
  return body;
}

/**
 * Write the dialog again in the current language, or stop listening once it is gone.
 * @param {{element: HTMLElement, listener: Function}} s - the dialog and the listener of the language change that
 *   calls this.
 */
function redrawShortcuts(s) {
  const { element } = s;
  if (!element.isConnected) {
    document.removeEventListener("cl:language", s.listener);
    return;
  }
  element.querySelector(".dialog-title").textContent = t("ui.hotkeys.title");
  element.querySelector(".dialog-body").replaceChildren(buildBody());
  element.querySelector(".dialog-head .btn").setAttribute("aria-label", t("ui.close"));
  element.querySelector(".dialog-foot .btn").textContent = t("ui.close");
}

/**
 * Show the shortcuts in a dialog (with a note when they are turned off in Settings).
 */
export function showShortcuts() {
  const { element } = openDialog({ title: t("ui.hotkeys.title"), body: buildBody() });
  const s = { element, listener: null };
  s.listener = redrawShortcuts.bind(null, s);
  document.addEventListener("cl:language", s.listener);
}
