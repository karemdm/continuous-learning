/**
 * The dialog that lists every keyboard shortcut (the global ones and those of the page on screen), grouped
 * by what they act on, the general ones first. Within a group a key is listed once: the meanings it has
 * there (one per mode) share its row. It is written again when the language changes while it is open, so
 * no text stays in the old language.
 * @module shell/shortcuts-dialog
 */

import { openDialog } from "./dialog.js";
import { hotkeysEnabled, listHotkeys } from "./hotkeys.js";
import { t } from "./i18n.js";

/** The groups of the list, in their order (a shortcut without a group is a general one). */
export const SHORTCUT_GROUPS = [
  "general", "images", "classes", "tools", "boxes", "shapes", "brush", "segment", "suggestions", "view",
];

/**
 * Sort the shortcuts into their groups, in the order of `SHORTCUT_GROUPS`, with one row per key in each
 * group.
 * @param {Array<{label: string, description: string, group: string|null}>} items - the shortcuts
 *   (`listHotkeys`).
 * @returns {Array<{group: string, rows: Array<{label: string, meanings: string[]}>}>} the groups that have
 *   a row.
 */
export function groupShortcuts(items) {
  const groups = new Map();
  for (const item of items) {
    const group = item.group ?? "general";
    const rows = groups.get(group) ?? new Map();
    groups.set(group, rows);
    const row = rows.get(item.label) ?? { label: item.label, meanings: [] };
    rows.set(item.label, row);
    if (!row.meanings.includes(item.description)) {
      row.meanings.push(item.description);
    }
  }
  const order = [...groups.keys()].sort((a, b) => groupRank(a) - groupRank(b));
  return order.map((group) => ({ group, rows: [...groups.get(group).values()] }));
}

/**
 * Give the place of a group in the list (a group the list does not know comes last).
 * @param {string} group - the group.
 * @returns {number} its rank.
 */
function groupRank(group) {
  return SHORTCUT_GROUPS.includes(group) ? SHORTCUT_GROUPS.indexOf(group) : SHORTCUT_GROUPS.length;
}

/**
 * Build the list of one group: its heading (when the list has more than one group) and a row per key.
 * @param {{group: string, rows: Array<{label: string, meanings: string[]}>}} part - the group.
 * @param {boolean} titled - true to write the heading.
 * @returns {HTMLElement} the section.
 */
function buildGroup(part, titled) {
  const section = document.createElement("section");
  section.className = "shortcuts-group";
  if (titled) {
    const title = document.createElement("h3");
    title.className = "shortcuts-title";
    title.textContent = t(`ui.hotkeys.group.${part.group}`);
    section.append(title);
  }
  const list = document.createElement("dl");
  list.className = "shortcuts";
  for (const row of part.rows) {
    const key = document.createElement("dt");
    const cap = document.createElement("kbd");
    cap.textContent = row.label;
    key.append(cap);
    const meaning = document.createElement("dd");
    meaning.textContent = row.meanings.join(" · ");
    list.append(key, meaning);
  }
  section.append(list);
  return section;
}

/**
 * Build the content of the dialog: the note when the shortcuts are off and the groups of keys with their
 * meaning.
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
  const parts = groupShortcuts(listHotkeys());
  body.append(...parts.map((part) => buildGroup(part, parts.length > 1)));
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
