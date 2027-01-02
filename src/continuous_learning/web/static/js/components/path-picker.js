/**
 * The Browse button of the path fields, and the picker it opens: one window like the Open dialog of the system,
 * the same in every place a path of the computer where the app runs is asked.
 *
 * A web page cannot read a real path, so the picker asks the server to list one folder at a time (`GET
 * /api/browse`) and for its quick places (`GET /api/browse/places`); the server only lists. The window has the
 * quick places, drives and recent folders on the left (`picker/picker-places.js`), a path bar that can be typed or
 * pasted into (`picker/picker-path.js`), a filter box, a list with name, time and type that sorts and answers the
 * keys (`picker/picker-list.js`), a file type choice set by the field, and Cancel and Use this folder (a folder
 * field) or Open (a file field); a field that takes a folder or a file (`either`) opens the file selected, else uses
 * the folder shown. The export fields add New folder (`picker/picker-new-folder.js`) and say when the
 * folder shown already has something in it. Typing a path in the field still works: the picker only writes into
 * it, when a folder or a file is chosen. It also tells the system of the browser, for the example path of an
 * export folder field.
 * @module components/path-picker
 */

import { api, errorText } from "../shell/api.js";
import { el } from "../shell/dom.js";
import { icon } from "../shell/icons.js";
import { t } from "../shell/i18n.js";
import { createList, showRows, usable } from "./picker/picker-list.js";
import { closeNewFolder, createNewFolder } from "./picker/picker-new-folder.js";
import { createPathBar, showPath, startTyping } from "./picker/picker-path.js";
import { folderOf, keepRecent, markPlace, quickPlaces, readRecent, showPlaces } from "./picker/picker-places.js";

/** The example of an export folder, one path on the system of the browser: two paths do not fit a phone. */
const EXPORT_EXAMPLES = { windows: "ui.export.folder.placeholder.windows", mac: "ui.export.folder.placeholder.mac", linux: "ui.export.folder.placeholder.linux" };
/** The file types of the type choice, and their names. */
const TYPES = { folders: "ui.browse.types.folders", images: "ui.browse.types.images", videos: "ui.browse.types.videos", csv: "ui.browse.types.csv", json: "ui.browse.types.json", xml: "ui.browse.types.xml", zip: "ui.browse.types.zip", all: "ui.browse.types.all" };
/** The mode of a field that takes a folder or a file: the files of its type choice are XML, or all files. */
const EITHER = "either";
const FOCUSABLE = 'button:not([disabled]):not([hidden]), input:not([hidden]), select:not([hidden]), [tabindex="0"]';

/**
 * Tell the system the browser runs on, to give its paths first.
 * @param {Navigator} agent - the browser (`userAgentData`, `platform`, `userAgent`).
 * @returns {"windows"|"mac"|"linux"} the system; Linux for any other.
 */
export function browserSystem(agent) {
  const name = agent.userAgentData?.platform || agent.platform || agent.userAgent || "";
  if (/mac|iphone|ipad/i.test(name)) {
    return "mac";
  }
  return /win/i.test(name) ? "windows" : "linux";
}

/**
 * Give the example of an export folder field: one path, written the way the system of the browser writes it.
 * @param {Navigator} [agent=navigator] - the browser.
 * @returns {string} the example, for the placeholder of the field.
 */
export function exportFolderExample(agent = navigator) {
  return t(EXPORT_EXAMPLES[browserSystem(agent)]);
}

/**
 * Make the Browse button of a path field, and its picker.
 * @param {Object} options - what to build.
 * @param {HTMLInputElement} options.input - the path field; the picker writes the choice into it.
 * @param {string} options.id - a unique prefix for the ids of the picker.
 * @param {string} [options.mode="folder"] - "folder" to choose a folder, "videos", "csv", "json", "xml" or "zip" to
 *   choose a file of that kind, or "either" to choose a folder or a file (XML first, or any file).
 * @param {string[]} [options.types=[]] - the file types a folder field shows, dimmed ("images"), first; "All
 *   files" is added. A folder field with none starts with folders only. A file field offers its own kind and All
 *   files.
 * @param {boolean} [options.create=false] - offer New folder (folder mode only), for the export fields.
 * @param {boolean} [options.needsEmpty=false] - say when the folder shown already has something in it.
 * @returns {{row: HTMLElement, setMode: Function}} `row` holds the field and the Browse button (put it where the
 *   field was); `setMode(mode)` changes what is chosen.
 */
export function createPathPicker({ input, id, mode = "folder", types = [], create = false, needsEmpty = false }) {
  const s = { input, id, mode, types, create, needsEmpty, data: null, token: 0, dialog: null };
  s.button = el("button", { type: "button", class: "btn btn-secondary", id: `${id}-browse`, "aria-haspopup": "dialog", "aria-expanded": "false" }, icon("folder"), el("span", { text: t("ui.browse.button") }));
  s.button.addEventListener("click", () => openPicker(s));
  s.go = (path, typed = false) => goTo(s, path, typed);
  s.goUp = () => goUp(s);
  s.open = (index) => openEntry(s, index);
  s.changed = () => updateChoose(s);
  s.row = el("div", { class: "input-row" }, input, s.button);
  return { row: s.row, setMode: (next) => setMode(s, next) };
}

/**
 * Change what the picker chooses.
 * @param {Object} s - the state of the picker.
 * @param {string} mode - "folder", "either", "csv", "json", "xml" or "zip".
 */
function setMode(s, mode) {
  s.mode = mode;
  closePicker(s, false);
}

/**
 * Build the window of the picker, once.
 * @param {Object} s - the state of the picker.
 * @returns {HTMLDialogElement} the window.
 */
function buildDialog(s) {
  s.title = el("h2", { class: "dialog-title", id: `${s.id}-title` });
  const closeX = el("button", { type: "button", class: "btn btn-secondary btn-icon", "aria-label": t("ui.close"), onclick: () => closePicker(s, true) }, icon("close"));
  s.up = el("button", { type: "button", class: "btn btn-secondary btn-icon", id: `${s.id}-up`, "aria-label": t("ui.browse.up"), title: t("ui.browse.up"), onclick: () => goUp(s) }, icon("up"));
  const edit = el("button", { type: "button", class: "btn btn-secondary btn-icon", id: `${s.id}-edit`, "aria-label": t("ui.browse.type_path"), title: t("ui.browse.type_path"), onclick: () => startTyping(s) }, icon("edit"));
  s.filter = el("input", { class: "input path-filter", id: `${s.id}-filter`, type: "search", autocomplete: "off", spellcheck: "false", placeholder: t("ui.browse.filter"), "aria-label": t("ui.browse.filter"), oninput: () => filterRows(s) });
  const made = createNewFolder(s);
  s.places = el("nav", { class: "path-places", "aria-label": t("ui.browse.places") });
  s.note = el("p", { class: "muted path-note", id: `${s.id}-note`, role: "status" });
  s.type = el("select", { class: "input path-type", id: `${s.id}-type`, "aria-label": t("ui.browse.type"), onchange: () => load(s, s.data?.path ?? "") });
  s.cancel = el("button", { type: "button", class: "btn btn-secondary", text: t("ui.browse.cancel"), onclick: () => closePicker(s, true) });
  s.choose = el("button", { type: "button", class: "btn btn-primary", id: `${s.id}-choose`, onclick: () => chooseShown(s) });
  const tools = el("div", { class: "path-tools" }, s.up, createPathBar(s), edit, s.filter, made.button);
  const main = el("div", { class: "path-main" }, s.places, createList(s));
  const foot = el("div", { class: "dialog-foot path-foot" }, s.type, s.cancel, s.choose);
  s.dialog = el("dialog", { class: "dialog path-dialog", id: `${s.id}-dialog`, "aria-labelledby": s.title.id }, el("div", { class: "dialog-head" }, s.title, closeX), tools, made.form, main, s.note, foot);
  s.dialog.addEventListener("keydown", (event) => dialogKey(s, event));
  s.dialog.addEventListener("paste", (event) => dialogPaste(s, event));
  s.dialog.addEventListener("cancel", (event) => {
    event.preventDefault();
    closePicker(s, true);
  });
  s.dialog.addEventListener("click", (event) => event.target === s.dialog && closePicker(s, true));
  return s.dialog;
}

/**
 * Fill the file type choice: the types of the field (folders only for a folder field without any), then All files.
 * @param {Object} s - the state of the picker.
 */
function fillTypes(s) {
  let kinds = [s.mode === EITHER ? "xml" : s.mode];
  if (s.mode === "folder") {
    kinds = s.types.length ? s.types : ["folders"];
  }
  s.type.replaceChildren(...[...kinds, "all"].map((kind) => el("option", { value: kind, text: t(TYPES[kind]) })));
}

/**
 * Open the picker at the folder typed in the field, else the last one chosen for this kind of pick, else home.
 * @param {Object} s - the state of the picker.
 */
function openPicker(s) {
  const dialog = s.dialog ?? buildDialog(s);
  s.title.textContent = t({ folder: "ui.browse.title_folder", [EITHER]: "ui.browse.title_either" }[s.mode] ?? "ui.browse.title_file");
  s.choose.textContent = t(s.mode === "folder" ? "ui.browse.use_folder" : "ui.browse.open");
  s.filter.value = "";
  s.data = null;
  fillTypes(s);
  closeNewFolder(s, false);
  document.body.append(dialog);
  dialog.showModal();
  s.leave = new AbortController();
  window.addEventListener("hashchange", () => closePicker(s, false), { signal: s.leave.signal });  // Back must not leave it over the next screen
  s.button.setAttribute("aria-expanded", "true");
  s.rows.focus();
  quickPlaces().then((places) => showPlaces(s, places));
  load(s, startFolder(s), { fallback: true, select: s.mode === "folder" ? null : s.input.value.trim() });
}

/**
 * Close the picker.
 * @param {Object} s - the state of the picker.
 * @param {boolean} refocus - give the focus back to the Browse button.
 */
function closePicker(s, refocus) {
  s.token += 1;
  s.leave?.abort();
  if (!s.dialog?.isConnected) {
    return;
  }
  s.dialog.close();
  s.dialog.remove();
  s.button.setAttribute("aria-expanded", "false");
  if (refocus) {
    s.button.focus();
  }
}

/**
 * Find the folder to start from: the folder typed, the one that holds the file typed, or the last one chosen.
 * @param {Object} s - the state of the picker.
 * @returns {string} an absolute path, or "" for the home folder.
 */
function startFolder(s) {
  const typed = s.input.value.trim();
  if (typed === "") {
    return readRecent(s)[0] ?? "";
  }
  return s.mode === "folder" ? typed : folderOf(typed);
}

/**
 * Ask the server for a folder and show it; a folder it refuses is explained and the folder shown stays.
 * @param {Object} s - the state of the picker.
 * @param {string} path - the folder ("" for home).
 * @param {Object} [options] - `drives` lists the drives; `fallback` shows home when the folder is refused;
 *   `select` is the path of an entry to select.
 * @returns {Promise<boolean>} true when the folder is shown.
 */
async function load(s, path, { drives = false, fallback = false, select = null } = {}) {
  const mine = ++s.token;
  const query = new URLSearchParams({ path, drives: String(drives) });
  if (s.type.value !== "folders") {
    query.set("files", s.type.value);
  }
  s.note.textContent = t("ui.browse.loading");
  try {
    const data = await api(`/api/browse?${query}`, { quiet: true });
    if (mine === s.token) {
      s.data = data;
      render(s, select);
    }
    return mine === s.token;
  } catch (failure) {
    if (mine !== s.token) {
      return false;
    }
    if (fallback && path !== "") {
      await load(s, "");
    }
    s.note.textContent = errorText(failure);
    return false;
  }
}

/**
 * Open a folder; a path typed or pasted that is a file opens the folder that holds it, the file selected.
 * @param {Object} s - the state of the picker.
 * @param {string} path - the path.
 * @param {boolean} typed - the path was typed or pasted.
 * @returns {Promise<boolean>} true when the path (or the file in it) is shown; false when it was refused.
 */
async function goTo(s, path, typed) {
  const plain = path.trim().replace(/^(["'])(.*)\1$/, "$2");
  s.filter.value = "";
  if (await load(s, plain)) {
    return true;
  }
  if (!typed || s.mode === "folder") {
    return false;
  }
  const refused = s.note.textContent;
  await load(s, folderOf(plain), { select: plain });
  if (s.active < 0) {
    s.note.textContent = refused;
  }
  return s.active >= 0;
}

/**
 * Go up one folder (from the root of a drive to the list of drives) and select the folder left.
 * @param {Object} s - the state of the picker.
 */
function goUp(s) {
  const data = s.data;
  if (!data || data.path === "") {
    return;
  }
  s.filter.value = "";
  if (data.parent !== null) {
    load(s, data.parent, { select: data.path });
  } else if (data.drives.length) {
    load(s, "", { drives: true, select: data.path });
  }
}

/**
 * Show the listing.
 * @param {Object} s - the state of the picker.
 * @param {string|null} select - the path of an entry to select.
 */
function render(s, select) {
  const { data } = s;
  showPath(s);
  markPlace(s);
  s.up.disabled = data.path === "" || (data.parent === null && data.drives.length === 0);
  s.make.hidden = !s.create || s.mode !== "folder" || data.path === "";
  showRows(s, select);
  s.note.textContent = noteText(s, data);
}

/**
 * Apply the filter box: show the rows it keeps and the note that goes with them.
 * @param {Object} s - the state of the picker.
 */
function filterRows(s) {
  showRows(s);
  s.note.textContent = noteText(s, s.data);
}

/**
 * Choose the note under the list: too many entries, a folder that is not empty when the export needs it, a filter that keeps nothing, or none.
 * @param {Object} s - the state of the picker.
 * @param {Object} data - the listing.
 * @returns {string} the note, or "".
 */
function noteText(s, data) {
  if (data.truncated) {
    return t("ui.browse.truncated");
  }
  if (s.needsEmpty && data.path !== "" && data.empty === false) {
    return t("ui.browse.not_empty");
  }
  if (data.entries.length > 0 && s.view.length === 0) {
    return t("ui.browse.no_match");
  }
  if (data.entries.length === 0 && s.mode !== "folder") {
    return t("ui.browse.empty_files");
  }
  if (data.entries.length === 0) {
    return t(s.needsEmpty && data.empty ? "ui.browse.empty" : "ui.browse.empty_folders");
  }
  return "";
}

/**
 * Turn the main button on when it has something to choose: the folder shown, or the file selected.
 * @param {Object} s - the state of the picker.
 */
function updateChoose(s) {
  const entry = s.view[s.active];
  const file = Boolean(entry) && entry.kind !== "folder";
  if (s.mode === EITHER) {
    s.choose.textContent = t(file ? "ui.browse.open" : "ui.browse.use_folder");
    s.choose.disabled = !file && (!s.data || s.data.path === "");
  } else if (s.mode === "folder") {
    s.choose.disabled = !s.data || s.data.path === "";
  } else {
    s.choose.disabled = !entry || entry.kind === "folder";
  }
}

/**
 * Open the folder of a line, or choose its file.
 * @param {Object} s - the state of the picker.
 * @param {number} index - the line.
 */
function openEntry(s, index) {
  const entry = s.view[index];
  if (!entry || !usable(s, entry)) {
    return;
  }
  if (entry.kind === "folder") {
    s.filter.value = "";
    load(s, entry.path);
  } else {
    choose(s, entry.path, true);
  }
}

/**
 * Use this folder (the folder shown), or Open (the file selected).
 * @param {Object} s - the state of the picker.
 */
function chooseShown(s) {
  const entry = s.view[s.active];
  if (s.mode === "folder" || (s.mode === EITHER && (!entry || entry.kind === "folder"))) {
    choose(s, s.data.path);
  } else {
    openEntry(s, s.active);
  }
}

/**
 * Put a path in the field, keep its folder among the recent ones and close the picker.
 * @param {Object} s - the state of the picker.
 * @param {string} path - the path chosen.
 * @param {boolean} [file=false] - true when the path is a file (its folder is kept).
 */
function choose(s, path, file = false) {
  keepRecent(s, file ? folderOf(path) : path);
  s.input.value = path;
  s.input.dispatchEvent(new Event("input", { bubbles: true }));
  s.input.dispatchEvent(new Event("change", { bubbles: true }));
  closePicker(s, false);
  s.input.focus();
}

/**
 * The keys of the window: Esc closes it, Ctrl+L types a path, Tab stays inside; no key reaches the page below.
 * @param {Object} s - the state of the picker.
 * @param {KeyboardEvent} event - the key.
 */
function dialogKey(s, event) {
  event.stopPropagation();
  if (event.key === "Escape") {
    event.preventDefault();
    closePicker(s, true);
  } else if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "l") {
    event.preventDefault();
    startTyping(s);
  } else if (event.key === "Tab") {
    keepTab(s, event);
  }
}

/**
 * Keep the Tab key inside the window.
 * @param {Object} s - the state of the picker.
 * @param {KeyboardEvent} event - the key.
 */
function keepTab(s, event) {
  const items = [...s.dialog.querySelectorAll(FOCUSABLE)].filter((item) => item.getClientRects().length > 0);
  const first = items[0];
  const last = items[items.length - 1];
  if (event.shiftKey && document.activeElement === first) {
    event.preventDefault();
    last.focus();
  } else if (!event.shiftKey && document.activeElement === last) {
    event.preventDefault();
    first.focus();
  }
}

/**
 * A path pasted anywhere but a text field of the window opens at once.
 * @param {Object} s - the state of the picker.
 * @param {ClipboardEvent} event - the paste.
 */
function dialogPaste(s, event) {
  const text = event.clipboardData?.getData("text") ?? "";
  if (event.target.localName === "input" || text.trim() === "") {
    return;
  }
  event.preventDefault();
  goTo(s, text, true);
}
