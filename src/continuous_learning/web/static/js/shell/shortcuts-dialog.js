/**
 * The dialog that lists every keyboard shortcut (the global ones and those of the page on screen).
 * @module shell/shortcuts-dialog
 */

import { openDialog } from "./dialog.js";
import { hotkeysEnabled, listHotkeys } from "./hotkeys.js";
import { t } from "./i18n.js";

/**
 * Show the shortcuts in a dialog (with a note when they are turned off in Settings).
 */
export function showShortcuts() {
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
  openDialog({ title: t("ui.hotkeys.title"), body });
}
