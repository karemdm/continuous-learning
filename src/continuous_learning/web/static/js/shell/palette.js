/**
 * The command palette (Ctrl or Command + K, or the button of the top bar): one search box over the projects and the
 * commands of the screen on display (go to an area, Settings, Help, the shortcuts, the page's own actions). Typing
 * filters by name (accents and case ignored, best matches first), the arrow keys move through the results, Enter runs
 * the highlighted one and a click runs one. Every command shows its keys. The list is a `listbox` driven from the
 * search box (`aria-activedescendant`), so a screen reader hears the count and the highlighted result.
 *
 * It is a dialog like the others: a visible Close, Esc, a backdrop click and Back close it, and the focus returns to
 * where it was. It is written again when the language changes while it is open.
 * @module shell/palette
 */

import { api, quietly } from "./api.js";
import { openDialog } from "./dialog.js";
import { el } from "./dom.js";
import { listCommands } from "./hotkeys.js";
import { t } from "./i18n.js";
import { projectHref } from "./routes.js";
import { searchByName } from "./search.js";

/** At most this many results are drawn, so a long list of projects stays quick; typing narrows it. */
const MAX_RESULTS = 40;

/** The words for the kind of a result. */
const KINDS = { command: "ui.palette.kind.command", project: "ui.palette.kind.project" };

let counter = 0;
/** @type {Object|null} the palette on screen (see `showPalette`), so a change of language can write it again */
let open = null;

/**
 * Turn the commands and the projects into one list of results.
 * @param {Array<{id: string, name: string}>} projects - the projects of the application.
 * @param {Function} go - called with an address to open it.
 * @returns {Array<{id: string, name: string, kind: string, keys: string, run: Function}>} the commands first (without
 *   the palette itself), then the projects; `name` is what is searched and shown.
 */
export function buildResults(projects, go) {
  const commands = listCommands()
    .filter((item) => item.id !== "palette.open")
    .map((item) => ({ id: item.id, name: item.title, kind: "command", keys: item.keys, run: item.run }));
  const opened = projects.map((project) => ({
    id: `project.${project.id}`,
    name: project.name,
    kind: "project",
    keys: "",
    run: () => go(projectHref(project.id, "overview")),
  }));
  return [...commands, ...opened];
}

/**
 * Draw one result.
 * @param {{id: string, name: string, kind: string, keys: string}} item - the result.
 * @param {string} prefix - the id prefix of this palette.
 * @param {number} index - its place in the list.
 * @returns {HTMLElement} the option.
 */
function optionFor(item, prefix, index) {
  return el(
    "div",
    { class: "palette-option", role: "option", id: `${prefix}-${index}`, "aria-selected": "false", "data-index": index },
    el("span", { class: "palette-name", text: item.name }),
    el("span", { class: "palette-kind muted", text: t(KINDS[item.kind]) }),
    item.keys === "" ? null : el("kbd", { text: item.keys }),
  );
}

/**
 * Highlight the active result (also for the screen reader, through `aria-activedescendant`).
 * @param {Object} p - the state of the palette (see `showPalette`).
 */
function mark(p) {
  p.shown.forEach((item, index) => p.list.children[index].setAttribute("aria-selected", String(index === p.active)));
  const current = p.list.children[p.active];
  if (current) {
    p.input.setAttribute("aria-activedescendant", current.id);
    current.scrollIntoView?.({ block: "nearest" });
  } else {
    p.input.removeAttribute("aria-activedescendant");
  }
}

/**
 * Draw the results of what is typed, and say how many there are.
 * @param {Object} p - the state of the palette (see `showPalette`).
 */
function draw(p) {
  const found = searchByName(buildResults(p.projects, p.go), p.input.value);
  p.shown = found.slice(0, MAX_RESULTS);
  p.active = 0;
  p.list.replaceChildren(...p.shown.map((item, index) => optionFor(item, p.prefix, index)));
  p.status.textContent = p.shown.length === 0 ? t("ui.palette.none") : t("ui.palette.count", { count: p.shown.length });
  mark(p);
}

/**
 * Close the palette and run a result.
 * @param {Object} p - the state of the palette (see `showPalette`).
 * @param {number} index - the place of the result in the list.
 */
function run(p, index) {
  const item = p.shown[index];
  if (item) {
    p.dialog.close();  // first, so the focus is back before the command opens a dialog of its own
    item.run();
  }
}

/**
 * Move through the results and run one (the keys of the search box).
 * @param {Object} p - the state of the palette (see `showPalette`).
 * @param {KeyboardEvent} event - the key press.
 */
function onKey(p, event) {
  if (event.key === "ArrowDown" || event.key === "ArrowUp") {
    event.preventDefault();
    p.active = Math.max(0, Math.min(p.shown.length - 1, p.active + (event.key === "ArrowDown" ? 1 : -1)));
    mark(p);
  } else if (event.key === "Enter") {
    event.preventDefault();
    run(p, p.active);
  }
}

/**
 * Write the texts of the palette (title, buttons, search box) in the language in use.
 * @param {Object} p - the state of the palette (see `showPalette`).
 */
function writeTexts(p) {
  const { element } = p.dialog;
  element.querySelector(".dialog-title").textContent = t("ui.palette.title");
  element.querySelector(".dialog-head .btn").setAttribute("aria-label", t("ui.close"));
  element.querySelector(".dialog-foot .btn").textContent = t("ui.close");
  p.input.setAttribute("aria-label", t("ui.palette.search"));
  p.input.placeholder = t("ui.palette.search");
}

/**
 * Open an address of the application (the default way the palette goes to a project).
 * @param {string} href - the address, for example "#/p/p0001/overview".
 */
function openAddress(href) {
  window.location.hash = href;
}

/**
 * The language changed: write the palette on screen again, or forget it when it has closed.
 */
function onLanguage() {
  if (open?.dialog.element.isConnected) {
    writeTexts(open);
    draw(open);
  } else {
    document.removeEventListener("cl:language", onLanguage);
    open = null;
  }
}

/**
 * Open the command palette.
 * @param {Object} [options] - for the tests.
 * @param {Function} [options.go] - opens an address (default: sets the address of the page).
 */
export function showPalette({ go = openAddress } = {}) {
  const prefix = `palette-${++counter}`;
  const input = el("input", { type: "search", class: "input palette-input", role: "combobox", autocomplete: "off", "aria-expanded": "true", "aria-controls": `${prefix}-list`, "aria-autocomplete": "list", enterkeyhint: "go" });
  const list = el("div", { class: "palette-list", role: "listbox", id: `${prefix}-list` });
  const status = el("p", { class: "muted palette-status", role: "status" });
  const dialog = openDialog({ title: t("ui.palette.title"), body: el("div", { class: "palette" }, input, list, status), initialFocus: ".palette-input" });
  const p = { prefix, go, input, list, status, dialog, projects: [], shown: [], active: 0 };
  input.addEventListener("input", () => draw(p));
  input.addEventListener("keydown", (event) => onKey(p, event));
  list.addEventListener("click", (event) => {
    const option = event.target.closest?.(".palette-option");
    if (option) {
      run(p, Number(option.dataset.index));
    }
  });
  open = p;
  document.addEventListener("cl:language", onLanguage);
  writeTexts(p);
  draw(p);
  quietly(api("/api/projects", { quiet: true })).then((answer) => {
    if (dialog.element.isConnected && answer?.projects) {
      p.projects = answer.projects;
      draw(p);
    }
  });
}
