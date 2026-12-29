/**
 * The list of the picker, as the details view of a system file dialog: name, time it changed and type, sorted by
 * any of them (folders always first), narrowed by the filter box. One line is selected at a time; a click selects
 * it, a double click (or a tap) opens a folder or chooses a file. The keys: arrows, Home, End, Page Up and Page
 * Down move, Enter opens or chooses, Backspace (or Alt+Up) goes up, and typing the start of a name jumps to it.
 * @module components/picker/picker-list
 */

import { el } from "../../shell/dom.js";
import { formatDate } from "../../shell/format.js";
import { icon } from "../../shell/icons.js";
import { t } from "../../shell/i18n.js";

/** The columns, by the key they sort on, and their headings. */
const COLUMNS = { name: "ui.browse.column.name", modified: "ui.browse.column.modified", type: "ui.browse.column.type" };
/** How long the letters typed add up to one name to jump to, in ms. */
const JUMP_PAUSE = 800;
/** How many lines Page Up and Page Down move. */
const PAGE = 10;
/** The files drawn as images (the ones an import reads). */
const IMAGE_FILE = /\.(jpe?g|png|bmp|tiff?|webp)$/i;

/**
 * Build the head of the list (one sort button per column) and the list itself.
 * @param {Object} s - the state of the picker.
 * @returns {HTMLElement} the table.
 */
export function createList(s) {
  s.sort = { key: "name", up: true };
  s.jump = { text: "", at: 0 };
  s.view = [];
  s.active = -1;
  s.head = el("div", { class: "path-head" }, ...Object.keys(COLUMNS).map((key) => sortButton(s, key)));
  s.rows = el("ul", { class: "path-rows", id: `${s.id}-rows`, role: "listbox", tabindex: "0", "aria-label": t("ui.browse.list") });
  s.rows.addEventListener("keydown", (event) => listKey(s, event));
  return el("div", { class: "path-table" }, s.head, s.rows);
}

/**
 * Make the sort button of one column.
 * @param {Object} s - the state of the picker.
 * @param {string} key - the column.
 * @returns {HTMLButtonElement} the button.
 */
function sortButton(s, key) {
  return el("button", { type: "button", class: `path-sort path-col-${key}`, title: t("ui.browse.sort"), "data-key": key, onclick: () => sortBy(s, key) }, el("span", { text: t(COLUMNS[key]) }), icon("up"));
}

/**
 * Sort by a column; the column already sorted on turns the order around.
 * @param {Object} s - the state of the picker.
 * @param {string} key - the column.
 */
export function sortBy(s, key) {
  s.sort = { key, up: s.sort.key === key ? !s.sort.up : true };
  showRows(s);
}

/**
 * Give the type of an entry in words.
 * @param {{name: string, kind: string}} entry - the entry.
 * @returns {string} "Folder", or the extension of a file in capitals.
 */
export function typeText(entry) {
  if (entry.kind === "folder") {
    return t("ui.browse.folder");
  }
  const dot = entry.name.lastIndexOf(".");
  return dot > 0 ? entry.name.slice(dot + 1).toUpperCase() : t("ui.browse.file");
}

/**
 * Compare two entries in the order chosen: folders first, then by the column, then by name.
 * @param {{key: string, up: boolean}} sort - the column and its direction.
 * @param {Object} a - an entry.
 * @param {Object} b - another.
 * @returns {number} the order.
 */
export function compareEntries(sort, a, b) {
  if ((a.kind === "folder") !== (b.kind === "folder")) {
    return a.kind === "folder" ? -1 : 1;
  }
  const byName = a.name.localeCompare(b.name, undefined, { numeric: true, sensitivity: "base" });
  let order = byName;
  if (sort.key === "modified") {
    order = (a.modified ?? "").localeCompare(b.modified ?? "") || byName;
  } else if (sort.key === "type") {
    order = typeText(a).localeCompare(typeText(b)) || byName;
  }
  return sort.up ? order : -order;
}

/**
 * Show the entries the filter keeps, in the order chosen, none selected.
 * @param {Object} s - the state of the picker.
 * @param {string|null} [select=null] - the path of an entry to select (the folder just left by going up).
 */
export function showRows(s, select = null) {
  const word = s.filter.value.trim().toLocaleLowerCase();
  s.view = s.data.entries.filter((entry) => entry.name.toLocaleLowerCase().includes(word));
  s.view.sort((a, b) => compareEntries(s.sort, a, b));
  s.rows.replaceChildren(...s.view.map((entry, index) => row(s, entry, index)));
  for (const button of s.head.querySelectorAll(".path-sort")) {
    const on = button.dataset.key === s.sort.key;
    button.classList.toggle("is-sorted", on);
    button.classList.toggle("is-down", on && !s.sort.up);
  }
  s.active = -1;
  setActive(s, s.view.findIndex((entry) => entry.path === select));
}

/**
 * Tell whether an entry can be opened or chosen: a folder always, a file only when the picker chooses files.
 * @param {Object} s - the state of the picker.
 * @param {Object} entry - the entry.
 * @returns {boolean} true when it can.
 */
export function usable(s, entry) {
  return entry.kind === "folder" || s.mode !== "folder";
}

/**
 * Make the line of one entry.
 * @param {Object} s - the state of the picker.
 * @param {{name: string, path: string, kind: string, modified: string|null}} entry - the entry.
 * @param {number} index - its place in the list.
 * @returns {HTMLLIElement} the line.
 */
function row(s, entry, index) {
  const folder = entry.kind === "folder";
  const line = el(
    "li",
    { class: "path-row", id: `${s.id}-row-${index}`, role: "option", "aria-selected": "false", "aria-disabled": usable(s, entry) ? null : "true", title: entry.path },
    el("span", { class: "path-col-name" }, icon(folder ? "folder" : IMAGE_FILE.test(entry.name) ? "image" : "tasks"), el("span", { class: "path-name", text: entry.name })),
    el("span", { class: "path-col-modified", text: entry.modified ? formatDate(entry.modified) : "" }),
    el("span", { class: "path-col-type", text: typeText(entry) }),
  );
  line.addEventListener("click", (event) => rowClick(s, index, event));
  line.addEventListener("dblclick", () => s.open(index));
  return line;
}

/**
 * Select the line clicked; a tap opens it at once, as there is no double tap.
 * @param {Object} s - the state of the picker.
 * @param {number} index - the line.
 * @param {PointerEvent} event - the click.
 */
function rowClick(s, index, event) {
  setActive(s, index);
  if (event.pointerType === "touch") {
    s.open(index);
  }
}

/**
 * Select one line (or none) and keep it in view.
 * @param {Object} s - the state of the picker.
 * @param {number} index - the line, -1 for none.
 */
export function setActive(s, index) {
  s.rows.children[s.active]?.setAttribute("aria-selected", "false");
  s.active = index >= 0 && index < s.view.length ? index : -1;
  const line = s.rows.children[s.active];
  if (line) {
    line.setAttribute("aria-selected", "true");
    s.rows.setAttribute("aria-activedescendant", line.id);
    line.scrollIntoView?.({ block: "nearest" });
  } else {
    s.rows.removeAttribute("aria-activedescendant");
  }
  s.changed();
}

/**
 * Find the next line whose name starts with the letters typed, from the line selected.
 * @param {Object} s - the state of the picker.
 * @param {string} letter - the letter typed.
 * @returns {number} the line, or -1.
 */
export function jumpTo(s, letter) {
  const now = Date.now();
  s.jump.text = now - s.jump.at > JUMP_PAUSE ? letter : s.jump.text + letter;
  s.jump.at = now;
  const word = s.jump.text.toLocaleLowerCase();
  const from = s.jump.text.length === 1 ? s.active + 1 : Math.max(s.active, 0);
  for (let step = 0; step < s.view.length; step += 1) {
    const index = (from + step) % s.view.length;
    if (s.view[index].name.toLocaleLowerCase().startsWith(word)) {
      return index;
    }
  }
  return -1;
}

/**
 * Give the line a moving key goes to.
 * @param {Object} s - the state of the picker.
 * @param {string} key - the key.
 * @returns {number|null} the line, or null when the key does not move.
 */
function moveTarget(s, key) {
  const last = s.view.length - 1;
  const moves = { ArrowDown: s.active + 1, ArrowUp: s.active - 1, Home: 0, End: last, PageDown: s.active + PAGE, PageUp: s.active - PAGE };
  if (!(key in moves) || last < 0) {
    return null;
  }
  return Math.min(Math.max(moves[key], 0), last);
}

/**
 * The keys of the list.
 * @param {Object} s - the state of the picker.
 * @param {KeyboardEvent} event - the key.
 */
function listKey(s, event) {
  const target = event.altKey ? null : moveTarget(s, event.key);
  if (target !== null) {
    setActive(s, target);
  } else if (event.key === "Enter" && s.active >= 0) {
    s.open(s.active);
  } else if (event.key === "Backspace" || (event.altKey && event.key === "ArrowUp")) {
    s.goUp();
  } else if (event.key.length === 1 && event.key !== " " && !event.ctrlKey && !event.metaKey && !event.altKey) {
    const found = jumpTo(s, event.key);
    if (found >= 0) {
      setActive(s, found);
    }
  } else {
    return;
  }
  event.preventDefault();
}
