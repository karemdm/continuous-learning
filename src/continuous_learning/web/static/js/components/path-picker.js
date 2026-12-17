/**
 * The Browse button of the import dialogs: a picker of folders and files on the computer where the app runs.
 *
 * A web page cannot read a real path, so the picker asks the server (`GET /api/browse`) to list one folder at a
 * time: it starts at the folder typed in the field (else the home folder), has an up button, a home button and,
 * on Windows, a list of drives. In folder mode the field follows the folder being browsed, so it always shows what
 * will be imported, and "Use this folder" closes the list; in a file mode (CSV, JSON, XML) a click on a file fills it. Typing a path still works: the field is the same input as before and the picker
 * only writes into it.
 * @module components/path-picker
 */

import { api, errorText } from "../shell/api.js";
import { el } from "../shell/dom.js";
import { icon } from "../shell/icons.js";
import { t } from "../shell/i18n.js";

/**
 * Make the picker of a path field.
 * @param {Object} options - what to build.
 * @param {HTMLInputElement} options.input - the path field; the picker writes the choice into it.
 * @param {string} options.id - a unique prefix for the ids of the picker.
 * @param {string} [options.mode="folder"] - "folder" to choose a folder, or "csv", "json" or "xml" to choose a file.
 * @returns {{row: HTMLElement, panel: HTMLElement, setMode: Function}} `row` holds the field and the Browse
 *   button (put it where the field was), `panel` is the hidden list (put it below the field), `setMode(mode)`
 *   changes what is chosen and closes the list.
 */
export function createPathPicker({ input, id, mode = "folder" }) {
  const s = { input, id, mode, data: null, token: 0 };
  s.button = el("button", { type: "button", class: "btn btn-secondary", id: `${id}-browse`, "aria-expanded": "false", "aria-controls": `${id}-panel` }, icon("folder"), el("span", { text: t("ui.browse.button") }));
  s.where = el("p", { class: "picker-where", id: `${id}-where` });
  s.up = barButton(s, "up", "ui.browse.up", () => load(s, s.data?.parent ?? "", s.data?.parent == null && s.data?.drives.length > 0));
  s.home = barButton(s, "folder", "ui.browse.home", () => load(s, s.data?.home ?? "", false));
  s.drives = el("button", { type: "button", class: "btn btn-secondary btn-sm", text: t("ui.browse.drives"), onclick: () => load(s, "", true) });
  s.list = el("ul", { class: "picker-entries", role: "list", "aria-labelledby": `${id}-where` });
  s.note = el("p", { class: "muted", role: "status" });
  s.use = el("button", { type: "button", class: "btn btn-sm", text: t("ui.browse.use_folder"), onclick: () => choose(s, s.data.path) });
  s.panel = el("div", { class: "picker-panel", id: `${id}-panel`, hidden: true }, el("div", { class: "picker-bar" }, s.up, s.home, s.drives, s.use), s.where, s.note, s.list);
  s.row = el("div", { class: "input-row" }, input, s.button);
  s.button.addEventListener("click", () => toggle(s));
  return { row: s.row, panel: s.panel, setMode: (next) => setMode(s, next) };
}

/**
 * Make one icon button of the bar.
 * @param {Object} s - the state of the picker.
 * @param {string} name - the icon.
 * @param {string} key - the i18n key of its label.
 * @param {Function} onClick - what it does.
 * @returns {HTMLButtonElement} the button.
 */
function barButton(s, name, key, onClick) {
  return el("button", { type: "button", class: "btn btn-secondary btn-sm", "aria-label": t(key), title: t(key), onclick: onClick }, icon(name));
}

/**
 * Change what the picker chooses.
 * @param {Object} s - the state of the picker.
 * @param {string} mode - "folder", "csv", "json" or "xml".
 */
function setMode(s, mode) {
  s.mode = mode;
  close(s);
}

/**
 * Close the list.
 * @param {Object} s - the state of the picker.
 */
function close(s) {
  s.panel.hidden = true;
  s.button.setAttribute("aria-expanded", "false");
  s.token += 1;
}

/**
 * Open the list at the typed folder, or close it.
 * @param {Object} s - the state of the picker.
 */
function toggle(s) {
  if (!s.panel.hidden) {
    close(s);
    return;
  }
  s.panel.hidden = false;
  s.button.setAttribute("aria-expanded", "true");
  load(s, startFolder(s), false);
}

/**
 * Find the folder to start from: the folder typed, or the one that holds the file typed.
 * @param {Object} s - the state of the picker.
 * @returns {string} an absolute path, or "" for the home folder.
 */
function startFolder(s) {
  const typed = s.input.value.trim();
  if (typed === "" || s.mode === "folder") {
    return typed;
  }
  const cut = Math.max(typed.lastIndexOf("/"), typed.lastIndexOf("\\"));
  return cut > 0 ? typed.slice(0, cut + 1) : "";
}

/**
 * Ask the server for a folder and show it; a folder it refuses is explained and the home folder shows instead.
 * @param {Object} s - the state of the picker.
 * @param {string} path - the folder ("" for home).
 * @param {boolean} drives - true to list the drives.
 * @param {boolean} [retry=true] - fall back to the home folder when the path is refused.
 */
async function load(s, path, drives, retry = true) {
  const mine = ++s.token;
  const query = new URLSearchParams({ path, drives: String(drives) });
  if (s.mode !== "folder") {
    query.set("files", s.mode);
  }
  s.note.textContent = t("ui.browse.loading");
  try {
    const data = await api(`/api/browse?${query}`, { quiet: true });
    if (mine === s.token) {
      s.data = data;
      render(s);
    }
  } catch (failure) {
    if (mine !== s.token) {
      return;
    }
    s.note.textContent = errorText(failure);
    if (retry && path !== "") {
      await load(s, "", false, false);
      s.note.textContent = errorText(failure);
    }
  }
}

/**
 * Show the listing in the panel.
 * @param {Object} s - the state of the picker.
 */
function render(s) {
  const { data } = s;
  s.where.textContent = data.path === "" ? t("ui.browse.drives") : data.path;
  s.up.disabled = data.path === "" || (data.parent === null && data.drives.length === 0);
  s.drives.hidden = data.drives.length === 0;
  s.use.hidden = s.mode !== "folder" || data.path === "";
  s.note.textContent = data.truncated ? t("ui.browse.truncated") : (data.entries.length === 0 ? t(s.mode === "folder" ? "ui.browse.empty_folders" : "ui.browse.empty_files") : "");
  s.list.replaceChildren(...data.entries.map((entry) => entryRow(s, entry)));
  follow(s, data.path);
}

/**
 * In folder mode, write the folder being browsed into the field (the list stays open); the drive list writes nothing.
 * @param {Object} s - the state of the picker.
 * @param {string} path - the folder shown.
 */
function follow(s, path) {
  if (s.mode !== "folder" || path === "" || s.input.value === path) {
    return;
  }
  s.input.value = path;
  s.input.dispatchEvent(new Event("input", { bubbles: true }));
}

/**
 * Make the line of one entry: a folder opens, a file is chosen.
 * @param {Object} s - the state of the picker.
 * @param {{name: string, path: string, kind: string}} entry - the entry.
 * @returns {HTMLLIElement} the list item.
 */
function entryRow(s, entry) {
  const isFolder = entry.kind === "folder";
  const button = el("button", { type: "button", class: "picker-entry", onclick: () => (isFolder ? load(s, entry.path, false) : choose(s, entry.path)) }, icon(isFolder ? "folder" : "tasks"), el("span", { text: entry.name }));
  return el("li", {}, button);
}

/**
 * Put a path in the field and close the list.
 * @param {Object} s - the state of the picker.
 * @param {string} path - the path chosen.
 */
function choose(s, path) {
  s.input.value = path;
  s.input.dispatchEvent(new Event("input", { bubbles: true }));
  s.input.dispatchEvent(new Event("change", { bubbles: true }));
  close(s);
  s.input.focus();
}
