/**
 * The command palette (Ctrl or Command + K, or the button of the top bar): one search box over the projects and the
 * commands of the screen on display (go to an area, Settings, Help, the shortcuts, the page's own actions). Typing
 * filters by name (accents and case ignored, best matches first), the arrow keys move through the results, Enter runs
 * the highlighted one and a click runs one. Every command shows its keys. The results are grouped by kind under a
 * small heading (Commands, Projects, Classes, Images), the same way with or without a text typed; a class also names
 * its project. The list is a `listbox` of groups driven from the search box (`aria-activedescendant`), so a screen
 * reader hears the count, the group and the highlighted result.
 *
 * It opens as a light panel: the search box, the results with their keys and, under them, how many there are, with no
 * visible title or X (the title stays for screen readers). A project result names its annotation types and marks the
 * open project. Esc, a click outside and Back close it, and the focus returns to where it was.
 * It is written again when the language changes while it is open.
 * @module shell/palette
 */

import { api, quietly } from "./api.js";
import { currentProject } from "./current-project.js";
import { Debounce } from "./debounce.js";
import { openDialog } from "./dialog.js";
import { el } from "./dom.js";
import { listCommands } from "./hotkeys.js";
import { t } from "./i18n.js";
import { projectHref } from "./routes.js";
import { searchByName } from "./search.js";
import { chosenType, loadTypes } from "./types.js";

/** At most this many results are drawn, so a long list of projects stays quick; typing narrows it. */
const MAX_RESULTS = 40;

/** The heading of each kind of result, in the order of the groups. */
const GROUPS = {
  command: "ui.palette.group.command",
  project: "ui.palette.group.project",
  class: "ui.palette.group.class",
  image: "ui.palette.group.image",
};
/** An image is searched by file name from this many characters, after this many milliseconds without typing. */
const IMAGE_MIN = 2;
const IMAGE_WAIT_MS = 250;
const IMAGE_COUNT = 8;

let counter = 0;
/** @type {Object|null} the palette on screen (see `showPalette`), so a change of language can write it again */
let open = null;

/**
 * Say what tells two projects apart besides their name: their annotation types, and that it is the open one.
 * @param {{types?: string[]}} project - the project as `GET /api/projects` gave it.
 * @param {boolean} current - whether it is the project on display.
 * @returns {string} for example "Detection, Segmentation · Current".
 */
function projectDetail(project, current) {
  const types = (project.types ?? []).map((type) => t(`ui.type.${type}.chip`)).join(", ");
  return [types, current ? t("ui.palette.current") : ""].filter(Boolean).join(" · ");
}

/**
 * Turn the commands, the projects, the classes of the open project and the images found into one list of results.
 * @param {{projects: Array<{id: string, name: string, types?: string[]}>, classes: Array<{id: string, name: string}>, images: Array<{id: string, name: string}>, projectId: string|null}} found - what is known.
 * @param {Function} go - called with an address to open it.
 * @returns {Array<{id: string, name: string, kind: string, keys: string, run: Function}>} the commands first (without
 *   the palette itself), then the projects, the classes (they open the images of the class) and, last, the images
 *   (they open Data on that image; already matched by the server, so the text is not matched again); `name` is what is
 *   searched and shown.
 */
export function buildResults({ projects, classes, images, projectId }, go) {
  const commands = listCommands()
    .filter((item) => item.id !== "palette.open")
    .map((item) => ({ id: item.id, name: item.title, kind: "command", keys: item.keys, run: item.run }));
  const opened = projects.map((project) => ({
    id: `project.${project.id}`,
    name: project.name,
    kind: "project",
    detail: projectDetail(project, project.id === projectId),
    keys: "",
    run: () => go(projectHref(project.id, "overview")),
  }));
  const data = (query) => () => go(projectHref(projectId, "data", null, null, { ...query, tab: "images" }));  // the filter shows on Images
  const projectName = projects.find((project) => project.id === projectId)?.name ?? "";
  const ofClasses = classes.map((item) => ({ id: `class.${item.id}`, name: item.name, kind: "class", detail: projectName, keys: "", run: data({ class: item.id }) }));
  const ofImages = images.map((item) => ({ id: `image.${item.id}`, name: item.name, kind: "image", keys: "", run: data({ ids: item.id }), matched: true }));
  return [...commands, ...opened, ...ofClasses, ...ofImages];
}

/**
 * Draw one result.
 * @param {{id: string, name: string, kind: string, keys: string, detail?: string}} item - the result.
 * @param {string} prefix - the id prefix of this palette.
 * @param {number} index - its place in the list.
 * @returns {HTMLElement} the option.
 */
function optionFor(item, prefix, index) {
  return el(
    "div",
    { class: "palette-option", role: "option", id: `${prefix}-${index}`, "aria-selected": "false", "data-index": index },
    el("span", { class: "palette-name", text: item.name }),
    item.detail ? el("span", { class: "palette-detail muted", text: item.detail }) : null,
    item.keys === "" ? null : el("kbd", { text: item.keys }),
  );
}

/**
 * Highlight the active result (also for the screen reader, through `aria-activedescendant`).
 * @param {Object} p - the state of the palette (see `showPalette`).
 */
function mark(p) {
  p.options.forEach((option, index) => option.setAttribute("aria-selected", String(index === p.active)));
  const current = p.options[p.active];
  if (current) {
    p.input.setAttribute("aria-activedescendant", current.id);
    current.scrollIntoView?.({ block: "nearest" });
  } else {
    p.input.removeAttribute("aria-activedescendant");
  }
}

/**
 * Draw one group of results under its heading.
 * @param {Object} p - the state of the palette (see `showPalette`).
 * @param {string} kind - the kind of the results of the group.
 * @returns {HTMLElement|null} the group, or null when no result is of that kind.
 */
function groupFor(p, kind) {
  const options = p.options.filter((option) => p.shown[Number(option.dataset.index)].kind === kind);
  if (options.length === 0) {
    return null;
  }
  const id = `${p.prefix}-${kind}`;
  return el("div", { class: "palette-group", role: "group", "aria-labelledby": id }, el("div", { class: "palette-group-title", id, role: "presentation", text: t(GROUPS[kind]) }), ...options);
}

/**
 * Draw the results of what is typed, grouped by kind, and say how many there are.
 * @param {Object} p - the state of the palette (see `showPalette`).
 */
function draw(p) {
  const all = buildResults(p, p.go);
  const found = [...searchByName(all.filter((item) => !item.matched), p.input.value), ...all.filter((item) => item.matched)];
  const order = Object.keys(GROUPS);
  // the best matches first inside each group; the groups keep one order, so the highlight walks the list from top
  p.shown = found.slice(0, MAX_RESULTS).sort((a, b) => order.indexOf(a.kind) - order.indexOf(b.kind));
  p.active = 0;
  p.options = p.shown.map((item, index) => optionFor(item, p.prefix, index));
  p.list.replaceChildren(...order.map((kind) => groupFor(p, kind)).filter(Boolean));
  p.status.textContent = p.shown.length === 0 ? t("ui.palette.none") : t("ui.palette.count", { count: p.shown.length });
  mark(p);
}

/**
 * Read the images whose name has a text and show them, unless the person typed on (an answer that arrives late is
 * dropped).
 * @param {Object} p - the state of the palette (see `showPalette`).
 * @param {string} text - the text looked for.
 */
async function fetchImages(p, text) {
  const path = `/api/projects/${p.projectId}/images?limit=${IMAGE_COUNT}&q=${encodeURIComponent(text)}`;
  const answer = await quietly(api(path, { quiet: true }));
  if (p.dialog.element.isConnected && p.input.value.trim() === text) {
    p.images = (answer?.items ?? []).map((item) => ({ id: item.id, name: item.name }));
    draw(p);
  }
}

/**
 * Look for images by file name a moment after the person stopped typing.
 * @param {Object} p - the state of the palette (see `showPalette`).
 */
function searchImages(p) {
  p.later.cancel();
  const text = p.input.value.trim();
  if (p.projectId === null || text.length < IMAGE_MIN) {
    if (p.images.length > 0) {
      p.images = [];
      draw(p);
    }
    return;
  }
  p.later.run(text);
}

/**
 * Read the classes of the open project (the type the person works on) for the palette.
 * @param {Object} p - the state of the palette (see `showPalette`).
 */
async function loadClasses(p) {
  const types = await quietly(loadTypes(p.projectId));
  if (types && p.dialog.element.isConnected) {
    p.classes = (types.find((item) => item.id === chosenType(p.projectId, types))?.classes ?? []).map((item) => ({ id: item.id, name: item.name }));
    draw(p);
  }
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
 * Write the texts of the palette (title for screen readers, search box) in the language in use.
 * @param {Object} p - the state of the palette (see `showPalette`).
 */
function writeTexts(p) {
  const { element } = p.dialog;
  element.querySelector(".dialog-title").textContent = t("ui.palette.title");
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
  const input = el("input", { type: "text", class: "input palette-input", role: "combobox", autocomplete: "off", "aria-expanded": "true", "aria-controls": `${prefix}-list`, "aria-autocomplete": "list", enterkeyhint: "go" });
  const list = el("div", { class: "palette-list", role: "listbox", id: `${prefix}-list` });
  const status = el("p", { class: "muted palette-status", role: "status" });
  const dialog = openDialog({ title: t("ui.palette.title"), body: el("div", { class: "palette" }, input, list, status), initialFocus: ".palette-input", closeButton: false });
  dialog.element.classList.add("dialog-palette");
  dialog.element.querySelector(".dialog-head .btn")?.remove();  // Esc and a click outside close it
  const projectId = currentProject()?.id ?? null;
  const p = { prefix, go, input, list, status, dialog, projectId, projects: [], classes: [], images: [], shown: [], options: [], active: 0 };
  p.later = new Debounce((text) => fetchImages(p, text), IMAGE_WAIT_MS);
  input.addEventListener("input", () => {
    draw(p);
    searchImages(p);
  });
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
  if (projectId !== null) {
    loadClasses(p);
  }
  quietly(api("/api/projects", { quiet: true })).then((answer) => {
    if (dialog.element.isConnected && answer?.projects) {
      p.projects = answer.projects;
      draw(p);
    }
  });
}
