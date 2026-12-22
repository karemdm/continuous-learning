/**
 * The Projects page: the list of projects as a table (or tiles, the choice is remembered) with a search (name,
 * description or id, kept for the tab), a sort (the column headers, or a compact control on a phone and in tiles,
 * also kept for the tab) and, when the projects use two types or more, chips that keep one type (with counts), the
 * empty state with the three first steps, the damaged folders in a small warning, the dialogs to create, rename,
 * describe and delete, and the export and import of a whole project (`archive-panel.js`). Back to the list finds it
 * at the scroll it was left at.
 *
 * The page markup is `<template id="view-projects">` in `index.html` (texts translated by `data-i18n`); this
 * module fills the parts that depend on the data.
 * @module pages/projects
 */

import { mountArchive } from "../components/archive-panel.js";
import { openExampleDialog } from "../components/example-dialog.js";
import { changeTypeDialog } from "../components/change-type-dialog.js";
import { damagedItem } from "../components/damaged-folders.js";
import { labeledCount, projectCard, projectRow } from "../components/project-card.js";
import { TYPE_ICONS } from "../components/type-card.js";
import { deleteProjectDialog, editProjectDialog, newProjectDialog } from "../components/project-dialogs.js";
import { saveTemplateDialog } from "../components/template-dialogs.js";
import { api, errorText, quietly } from "../shell/api.js";
import { Debounce } from "../shell/debounce.js";
import { el } from "../shell/dom.js";
import { formatNumber } from "../shell/format.js";
import { currentProject, setCurrentProject } from "../shell/current-project.js";
import { t } from "../shell/i18n.js";
import { icon } from "../shell/icons.js";
import { readSessionValue, readSetting, writeSessionValue, writeSetting } from "../shell/store.js";
import { showToast } from "../shell/toast.js";
import { CLASSIFICATION } from "../shell/types.js";
import { projectHref } from "../shell/routes.js";


/** What each column sorts by: the value of a project (text or number; null when unknown, which always goes last). */
const SORT_VALUES = {
  name: (project) => project.name,
  type: (project) => project.typeList.map((item) => t(`ui.type.${item.id}.chip`)).join(", "),
  classes: (project) => project.classes.length,
  images: (project) => project.images,
  labeled: (project) => (project.images === null ? null : labeledCount(project)),
  updated: (project) => project.updated,
};
/** The columns that start with the largest or newest value; the others start A to Z. */
const FIRST_DESCENDING = new Set(["classes", "images", "labeled", "updated"]);
/** How long the list waits after the last scroll before it remembers where it is (milliseconds). */
const SCROLL_SAVE_DELAY = 150;
/** Where the list remembers its scroll: the history entry of the list, so Back finds it and a new visit starts on top. */
const SCROLL_KEY = "projectsScroll";

/** The Projects page on screen (its scroll is remembered only while it is shown) and the delayed save. */
const place = { root: null, later: new Debounce(keepScroll, SCROLL_SAVE_DELAY) };

/**
 * Remember the scroll of the list in its history entry; once the list has left the screen, stop listening.
 */
export function keepScroll() {
  place.later.cancel();
  if (!place.root?.isConnected) {
    window.removeEventListener("scroll", keepScrollSoon);
    return;
  }
  window.history.replaceState({ ...window.history.state, [SCROLL_KEY]: window.scrollY }, "");
}

/**
 * Remember the scroll once the person stops scrolling (a save on every scroll event would slow the browser down).
 */
function keepScrollSoon() {
  place.later.run();
}

/**
 * Watch the scroll of the list and go back to where it was when the person came back to it (Back, or the language
 * redrawing the page); a new visit has no scroll kept and starts on top.
 * @param {HTMLElement} root - the Projects page.
 */
export function restoreScroll(root) {
  place.root = root;
  const top = Number(window.history.state?.[SCROLL_KEY]) || 0;
  if (top > 0) {
    window.scrollTo(0, top);
  }
  window.addEventListener("scroll", keepScrollSoon, { passive: true });
  root.addEventListener("click", keepScroll, true);  // a click that opens a project leaves before the timer ends
}

/**
 * Tell whether the person asked the system for less motion.
 * @returns {boolean} true when animations should be skipped.
 */
function reducedMotion() {
  return window.matchMedia("(prefers-reduced-motion: reduce)").matches;
}

/**
 * Show the page of a project.
 * @param {string} id - the project id.
 */
function openProject(id) {
  window.location.hash = projectHref(id);
}

/**
 * Shape a project of the list: its types and the counts of its first (primary) type, as the API gave them.
 * The list always speaks of the first type, so the classes and the labeled count do not depend on the type last
 * chosen in a project.
 * @param {Object} card - the project as `GET /api/project-cards` gave it (`type_list`, `images`, `references`).
 * @returns {Object} the project with `typeList`, `type`, `classes`, `images` and `references`.
 */
function listedProject(card) {
  const { type_list: typeList, ...project } = card;
  const primary = typeList[0];
  if (!primary) {
    return { ...project, typeList, type: CLASSIFICATION, classes: [], images: null };
  }
  return { ...project, typeList, type: primary.id, classes: primary.classes };
}

/**
 * Keep the projects whose name, description or id has the words of the search and that have the chosen type, in
 * the chosen order (a project whose value is unknown is last in both directions).
 * @param {Array<Object>} projects - every project, each with its `typeList`.
 * @param {string} query - what was typed.
 * @param {string} sort - a key of `SORT_VALUES`.
 * @param {string} [type=""] - the annotation type to keep ("" for every type).
 * @param {boolean} [descending] - the largest or newest first; by default what `FIRST_DESCENDING` says for the column.
 * @returns {Array<Object>} the projects to show.
 */
export function visibleProjects(projects, query, sort, type = "", descending = FIRST_DESCENDING.has(sort)) {
  const words = query.toLocaleLowerCase().split(/\s+/).filter(Boolean);
  const shown = projects.filter((project) => {
    const text = `${project.name} ${project.description} ${project.id}`.toLocaleLowerCase();
    return words.every((word) => text.includes(word)) && (!type || project.typeList.some((item) => item.id === type));
  });
  const value = SORT_VALUES[sort] ?? SORT_VALUES.updated;
  const sign = descending ? -1 : 1;
  const compare = (a, b) =>
    typeof a === "string" ? a.localeCompare(b, undefined, { sensitivity: "base", numeric: true }) : a - b;
  return shown.sort((a, b) => {
    const [x, y] = [value(a), value(b)];
    return x === null || y === null ? (x === null) - (y === null) : sign * compare(x, y) || a.id.localeCompare(b.id);
  });
}

/**
 * Read the order of the list: the column and its direction, kept for the tab like the search (a new visit starts
 * with the newest first).
 * @returns {{sort: string, descending: boolean}} the column (a key of `SORT_VALUES`) and whether the largest comes first.
 */
function readOrder() {
  const stored = readSessionValue("projects_sort", "updated");
  const sort = stored in SORT_VALUES ? stored : "updated";
  const direction = readSessionValue("projects_dir");
  return { sort, descending: direction ? direction === "desc" : FIRST_DESCENDING.has(sort) };
}

/**
 * Sort by a column: pressing the column in use flips its direction, another column starts in its own direction.
 * @param {string} sort - a key of `SORT_VALUES`.
 */
function chooseSort(sort) {
  const order = readOrder();
  writeSessionValue("projects_sort", sort);
  writeSessionValue("projects_dir", sort === order.sort ? (order.descending ? "asc" : "desc") : FIRST_DESCENDING.has(sort) ? "desc" : "asc");
}

/**
 * Count the projects of each annotation type; a project with two types counts in both.
 * @param {Array<Object>} projects - every project, each with its `typeList`.
 * @returns {Array<[string, number]>} the types used, in the order of `TYPE_ICONS`, with their counts.
 */
export function typeCounts(projects) {
  return Object.keys(TYPE_ICONS)
    .map((type) => [type, projects.filter((project) => project.typeList.some((item) => item.id === type)).length])
    .filter(([, count]) => count > 0);
}

/**
 * Build one chip of the type filter: its icon, its name and its count.
 * @param {string} type - the annotation type, or "" for All.
 * @param {number} count - the projects it keeps.
 * @param {string} chosen - the type chosen now.
 * @param {Function} onPick - called with the type when the chip is pressed.
 * @returns {HTMLElement} the chip.
 */
function typeChip(type, count, chosen, onPick) {
  return el(
    "button",
    { type: "button", class: "chip", "data-type": type || null, "aria-pressed": String(type === chosen), onclick: () => onPick(type) },
    type ? icon(TYPE_ICONS[type]) : null,
    el("span", { text: type ? t(`ui.type.${type}.chip`) : t("ui.projects.type_all") }),
    el("span", { class: "chip-count", text: formatNumber(count) }),
  );
}

/**
 * Draw the chips of the type filter: All, then each type the projects use. They show only with two types or more;
 * each count is of the projects the search finds, so the chips and the list agree.
 * @param {HTMLElement} bar - the place of the chips.
 * @param {Array<Object>} projects - every project.
 * @param {Array<Object>} found - the projects that have the words of the search (of any type).
 * @param {string} chosen - the type chosen ("" for All).
 * @param {Function} onPick - called with the type when a chip is pressed.
 */
function drawTypeChips(bar, projects, found, chosen, onPick) {
  const types = typeCounts(projects).map(([type]) => type);
  const counts = typeCounts(found).reduce((all, [type, count]) => all.set(type, count), new Map());
  bar.hidden = types.length < 2;
  bar.replaceChildren(
    ...(bar.hidden ? [] : [typeChip("", found.length, chosen, onPick), ...types.map((type) => typeChip(type, counts.get(type) ?? 0, chosen, onPick))]),
  );
}

/**
 * Show the order in use on the column headers (`aria-sort` and the arrow) and on the compact control.
 * @param {HTMLElement} root - the page.
 * @param {{sort: string, descending: boolean}} order - the order in use.
 */
function drawSortControls(root, order) {
  const way = order.descending ? "descending" : "ascending";
  for (const head of root.querySelectorAll("th[data-sort]")) {
    head.setAttribute("aria-sort", head.dataset.sort === order.sort ? way : "none");
  }
  root.querySelector("#projects-sort").value = order.sort;
  const flip = root.querySelector("#projects-sort-dir");
  flip.textContent = order.descending ? "↓" : "↑";
  flip.setAttribute("aria-label", t(order.descending ? "ui.projects.sort.desc" : "ui.projects.sort.asc"));
  flip.title = flip.getAttribute("aria-label");
}

/**
 * Fill the page with a listing.
 * @param {HTMLElement} root - the page.
 * @param {{projects: Array<Object>, damaged: Array<{id: string, code: string, file: string}>}} listing - the answer of the API.
 * @param {Object} actions - what the buttons of a row or a tile do (see `project-card.js`).
 * @param {string|null} highlight - the id of the project just renamed or described (shown as new), or null.
 */
function render(root, listing, actions, highlight) {
  const { projects, damaged } = listing;
  const q = (selector) => root.querySelector(selector);
  q("#projects-loading").hidden = true;
  q("#projects-buttons").hidden = false;  // shown with the list, so a click never lands on a button that moves
  q("#projects-error").hidden = true;
  q("#new-project").hidden = projects.length === 0;
  q("#example-project-top").hidden = projects.length === 0;
  q("#onboarding").hidden = projects.length > 0;
  q("#projects-toolbar").hidden = projects.length === 0;
  const trash = q("#projects-trash");
  trash.hidden = !(listing.trash > 0);  // the way to the deleted projects, only when there are some
  trash.replaceChildren(icon("trash"), el("span", { text: t("ui.projects.trash_link", { n: formatNumber(listing.trash ?? 0) }) }));

  const view = readSetting("projects_view", "list") === "tiles" ? "tiles" : "list";
  const used = typeCounts(projects).map(([type]) => type);
  const type = used.length > 1 && used.includes(readSetting("projects_type", "")) ? readSetting("projects_type", "") : "";
  const order = readOrder();
  const query = q("#projects-search").value.trim();
  drawTypeChips(q("#projects-types"), projects, visibleProjects(projects, query, order.sort), type, actions.pickType);
  const shown = visibleProjects(projects, query, order.sort, type, order.descending);
  q("#projects-toolbar").dataset.view = view;
  drawSortControls(root, order);
  for (const button of root.querySelectorAll("#projects-view button")) {
    button.setAttribute("aria-pressed", String(button.dataset.view === view));
  }
  q("#projects-count").textContent =
    shown.length === projects.length ? t("ui.projects.count", { count: projects.length }) : t("ui.projects.count_found", { count: projects.length, shown: shown.length });
  const noMatch = projects.length > 0 && shown.length === 0;
  q("#project-table-frame").hidden = view !== "list" || shown.length === 0;
  q("#project-grid").hidden = view !== "tiles" || shown.length === 0;
  q("#projects-no-match").hidden = !noMatch;
  q("#projects-no-match-text").textContent = noMatch ? t("ui.projects.no_match", { query: q("#projects-search").value.trim() }) : "";
  q("#project-rows").replaceChildren(...(view === "list" ? shown.map((project) => projectRow(project, actions)) : []));
  q("#project-grid").replaceChildren(...(view === "tiles" ? shown.map((project) => projectCard(project, actions)) : []));

  const section = q("#damaged");
  section.hidden = damaged.length === 0;
  q("#damaged-list").replaceChildren(
    ...damaged.map((item) => damagedItem(item, () => actions.refresh(null))),
  );

  const card = highlight ? root.querySelector(`[data-project="${highlight}"]`) : null;
  if (card) {
    card.classList.add("is-new");
    card.scrollIntoView({ block: "nearest", behavior: reducedMotion() ? "auto" : "smooth" });
    card.focus({ preventScroll: true });
  }
}

/**
 * Keep the projects of one annotation type (remembered like the sort) and draw the list again.
 * @param {Object} s - the state of the page: `{root, loaded, actions}`.
 * @param {string} type - the type, or "" for every type.
 */
function chooseType(s, type) {
  writeSetting("projects_type", type);
  if (s.loaded) {
    render(s.root, s.loaded, s.actions, null);
  }
}

/**
 * Read the list and draw it.
 * @param {Object} s - the state of the page: `{root, loaded, actions, archive}` (`loaded`: the last listing, `actions`: see
 *   `render`, `archive`: see `mountArchive`).
 * @param {string|null} highlight - the id of the card to highlight.
 */
async function refreshList(s, highlight) {
  const { root } = s;
  try {
    const [listing, deleted] = await Promise.all([api("/api/project-cards", { quiet: true }), quietly(api("/api/trash", { quiet: true }))]);
    const projects = listing.projects.map(listedProject);
    s.loaded = { ...listing, projects, trash: deleted?.projects.length ?? 0 };
    s.archive?.keepProjects(projects.map((project) => project.id));
    render(root, s.loaded, s.actions, highlight);
  } catch (error) {
    root.querySelector("#projects-loading").hidden = true;
    root.querySelector("#projects-buttons").hidden = false;
    root.querySelector("#projects-error").hidden = false;
    root.querySelector("#projects-error-text").textContent = errorText(error);
  }
}

/**
 * Find the project row that comes after a project of the list (the one before it when it is the last).
 * @param {HTMLElement} root - the Projects page.
 * @param {string} id - the project id.
 * @returns {string|null} the id of the neighbour, or null when the project is alone.
 */
function neighbourOf(root, id) {
  const row = root.querySelector(`[data-project="${id}"]`);
  return (row?.nextElementSibling ?? row?.previousElementSibling)?.dataset.project ?? null;
}

/**
 * Put the focus where a keyboard user goes on after a project left the list: its neighbour, or the search field.
 * @param {HTMLElement} root - the Projects page.
 * @param {string|null} id - the id of the neighbour (see `neighbourOf`).
 */
function focusAfterDelete(root, id) {
  const row = id ? root.querySelector(`[data-project="${id}"]`) : null;
  const target = row ? row.querySelector("a, button") ?? row : root.querySelector("#projects-search");
  if (target && !target.closest("[hidden]")) {
    target.focus();
  } else {
    root.querySelector("h1")?.focus();
  }
}

/**
 * Confirm and delete a project of the list; then draw the list again with the focus on the next row, or put the
 * project back when the toast Undo is pressed.
 * @param {HTMLElement} root - the Projects page.
 * @param {{id: string, name: string}} project - the project.
 * @param {Function} refresh - read the list again (called with the id to highlight, or null).
 * @returns {void}
 */
function deleteFromList(root, project, refresh) {
  const next = neighbourOf(root, project.id);
  deleteProjectDialog(
    project,
    () => {
      if (currentProject()?.id === project.id) {
        setCurrentProject(null);
      }
      return refresh(null).then(() => focusAfterDelete(root, next));
    },
    () => root.isConnected && refresh(project.id),  // Undo of the toast: the project is back in the list
  );
}

/**
 * Fill the Projects page (called when the page is shown, and again when the language changes).
 * @param {HTMLElement} root - the element that holds the cloned `view-projects` template.
 * @returns {Promise<void>} resolves when the list is shown (or the error is).
 */
export async function showProjects(root) {
  const s = { root, loaded: null, actions: null, archive: null };
  const refresh = (highlight) => refreshList(s, highlight);
  const archive = mountArchive(root, refresh);
  s.archive = archive;
  const actions = {
    refresh,
    open: (project) => openProject(project.id),
    exportArchive: (project) => archive.exportProject(project),
    saveTemplate: (project) => saveTemplateDialog(project),
    edit: (project) => editProjectDialog(project, "name", (saved) => refresh(saved.id)),
    changeType: (project) => changeTypeDialog(project, project.type, () => refresh(project.id)),
    pickType: (type) => chooseType(s, type),
    remove: (project) => deleteFromList(root, project, refresh),
  };
  s.actions = actions;
  const create = () =>
    newProjectDialog((project) => {
      showToast(t("ui.project.created_toast", { name: project.name }), { kind: "ok" });
      openProject(project.id);  // a new project is where the person goes next: its Overview says the first step
    });

  root.querySelector("#new-project").addEventListener("click", create);
  root.querySelector("#onboarding-create").addEventListener("click", create);
  const example = () => openExampleDialog(() => refresh(null));
  root.querySelector("#example-project-top").addEventListener("click", example);
  root.querySelector("#onboarding-example").addEventListener("click", example);
  const redraw = () => s.loaded && render(root, s.loaded, actions, null);
  const search = root.querySelector("#projects-search");
  search.value = readSessionValue("projects_query");  // the search is kept for the tab, like the filter and the view
  search.addEventListener("input", () => {
    writeSessionValue("projects_query", search.value);
    redraw();
  });
  root.querySelector("#projects-clear-search").addEventListener("click", () => {
    search.value = "";
    writeSessionValue("projects_query", "");
    redraw();
    search.focus();
  });
  root.querySelector("#projects-sort").addEventListener("change", (event) => {
    writeSessionValue("projects_sort", event.target.value);
    writeSessionValue("projects_dir", FIRST_DESCENDING.has(event.target.value) ? "desc" : "asc");
    redraw();
  });
  root.querySelector("#projects-sort-dir").addEventListener("click", () => {
    const order = readOrder();
    writeSessionValue("projects_dir", order.descending ? "asc" : "desc");
    redraw();
  });
  for (const head of root.querySelectorAll("th[data-sort] button")) {
    head.addEventListener("click", () => {
      chooseSort(head.closest("th").dataset.sort);
      redraw();
    });
  }
  for (const button of root.querySelectorAll("#projects-view button")) {
    button.addEventListener("click", () => {
      writeSetting("projects_view", button.dataset.view);
      redraw();
    });
  }
  root.querySelector("#projects-retry").addEventListener("click", () => refresh(null));
  await refresh(null);
  restoreScroll(root);
}
