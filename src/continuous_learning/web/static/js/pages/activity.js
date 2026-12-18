/**
 * The Activity page (`#/activity`): every job of the queue and its history, a page at a time, with the chips of the
 * top-bar panel (All, Running, Done, Failed or canceled, Versions) and a project filter. The rows are the ones of the
 * panel (`shell/activity.js`): what and which step, the project, the state and time, and a link to where each job shows.
 *
 * The jobs come from `GET /api/jobs` with `limit`, `offset`, `state` and `project`, so a long history is read one page
 * at a time; the page is read again every few seconds while it is visible. The chip Versions lists the history of the
 * versions of the chosen project (`GET /api/projects/{id}/version-history`), cut into pages here. The chip, the
 * project and the page are kept in the address (`?show=done&project=p0001&page=2`), so Back and a reload keep them.
 * @module pages/activity
 */

import { eventRow } from "../shell/activity-versions.js";
import { FILTERS, FILTER_TEXTS, jobRow, rememberNames } from "../shell/activity.js";
import { api } from "../shell/api.js";
import { el } from "../shell/dom.js";
import { formatNumber } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { readQuery } from "../shell/routes.js";

/** The rows of one page. */
export const PAGE_SIZE = 25;
const EVERY_MS = 3000;

/**
 * Read the chip, the project and the page from the address.
 * @param {string} hash - `window.location.hash`.
 * @returns {{show: string, project: string, page: number}} the choice; an unknown chip is All, the first page is 1.
 */
export function readChoice(hash) {
  const query = readQuery(hash);
  const page = Number.parseInt(query.page ?? "1", 10);
  return {
    show: Object.hasOwn(FILTERS, query.show ?? "") ? query.show : "all",
    project: /^p\d+$/.test(query.project ?? "") ? query.project : "",
    page: Number.isInteger(page) && page > 0 ? page : 1,
  };
}

/**
 * Write the choice as an address, leaving out what is the default.
 * @param {{show: string, project: string, page: number}} choice - the chip, the project and the page.
 * @returns {string} for example "#/activity?show=done&page=2".
 */
export function choiceHref(choice) {
  const query = new URLSearchParams();
  if (choice.show !== "all") query.set("show", choice.show);
  if (choice.project) query.set("project", choice.project);
  if (choice.page > 1) query.set("page", String(choice.page));
  const text = query.toString();
  return text ? `#/activity?${text}` : "#/activity";
}

/**
 * Give the address of the jobs of one page.
 * @param {{show: string, project: string, page: number}} choice - the chip, the project and the page.
 * @returns {string} the path of `GET /api/jobs` with its query.
 */
export function jobsPath(choice) {
  const query = new URLSearchParams({ limit: String(PAGE_SIZE), offset: String((choice.page - 1) * PAGE_SIZE) });
  for (const state of FILTERS[choice.show] ?? []) {
    query.append("state", state);
  }
  if (choice.project) query.set("project", choice.project);
  return `/api/jobs?${query}`;
}

/**
 * Put a message in the list, in place of the rows.
 * @param {Object} s - the state of the page.
 * @param {string} key - the text.
 */
function showMessage(s, key) {
  s.list.replaceChildren(el("li", { class: "menu-empty muted", text: t(key) }));
}

/**
 * Draw the pager: the range shown and the buttons (First, Previous, Next, Last), off at the ends.
 * @param {Object} s - the state of the page.
 * @param {number} shown - the rows on this page.
 * @param {number} total - the rows in all.
 */
function drawPager(s, shown, total) {
  const first = (s.choice.page - 1) * PAGE_SIZE;
  s.range.textContent = total > 0 ? t("ui.activity.page.range", { first: formatNumber(first + 1), last: formatNumber(first + shown), total: formatNumber(total) }) : "";
  s.lastPage = Math.max(1, Math.ceil(total / PAGE_SIZE));
  s.prev.disabled = s.first.disabled = s.choice.page <= 1;
  s.next.disabled = s.last.disabled = first + shown >= total;
  s.pager.hidden = total <= PAGE_SIZE && s.choice.page === 1;
}

/**
 * Draw one page of the history of the versions of the chosen project.
 * @param {Object} s - the state of the page.
 * @returns {Promise<void>} resolves when drawn.
 */
async function drawVersions(s) {
  const project = s.projects.find((item) => item.id === s.choice.project);
  if (!project) {
    showMessage(s, "ui.activity.page.versions_pick");
    drawPager(s, 0, 0);
    return;
  }
  let answer;
  try {
    answer = await api(`/api/projects/${project.id}/version-history`, { quiet: true });
  } catch (error) {
    showMessage(s, "ui.activity.versions.unreadable");
    return;
  }
  const first = (s.choice.page - 1) * PAGE_SIZE;
  const events = answer.events.slice(first, first + PAGE_SIZE);
  const manyTypes = (project.types?.length ?? 1) > 1;
  s.list.replaceChildren(...events.map((event) => eventRow(project.id, event, answer.notes, manyTypes)));
  if (events.length === 0) showMessage(s, "ui.activity.versions.none");
  drawPager(s, events.length, answer.events.length);
}

/**
 * Draw one page of jobs.
 * @param {Object} s - the state of the page.
 * @param {boolean} quiet - a refresh of the poll: a failed read leaves what was drawn.
 * @returns {Promise<void>} resolves when drawn.
 */
async function drawJobs(s, quiet) {
  const asked = choiceHref(s.choice);
  let answer;
  try {
    answer = await api(jobsPath(s.choice), { quiet: true });
  } catch (error) {
    if (!quiet) showMessage(s, "ui.activity.page.unreadable");
    return;
  }
  if (asked !== choiceHref(s.choice) || !s.list.isConnected) {
    return;  // the person chose something else meanwhile
  }
  s.list.replaceChildren(...answer.jobs.map(jobRow));
  if (answer.jobs.length === 0) showMessage(s, s.choice.show === "all" && !s.choice.project ? "ui.activity.none" : "ui.activity.none_here");
  drawPager(s, answer.jobs.length, answer.total ?? answer.jobs.length);
}

/**
 * Draw the chips, marking the chosen one, and the list.
 * @param {Object} s - the state of the page.
 * @param {boolean} [quiet=false] - a refresh of the poll.
 * @returns {Promise<void>} resolves when drawn.
 */
function drawList(s, quiet = false) {
  for (const chip of s.chips.children) {
    chip.setAttribute("aria-pressed", String(chip.dataset.activityFilter === s.choice.show));
  }
  s.list.dataset.showing = s.choice.show;
  return s.choice.show === "versions" ? drawVersions(s) : drawJobs(s, quiet);
}

/**
 * Change the choice, keep it in the address (without a new entry in the history) and draw again.
 * @param {Object} s - the state of the page.
 * @param {Object} change - the parts that change; any change but the page goes back to the first page.
 */
function choose(s, change) {
  s.choice = { ...s.choice, page: 1, ...change };
  window.history.replaceState(null, "", choiceHref(s.choice));
  drawList(s);
}

/**
 * Fill the project filter: All projects, then the projects by name.
 * @param {Object} s - the state of the page.
 */
function fillProjects(s) {
  const sorted = [...s.projects].sort((a, b) => a.name.localeCompare(b.name, undefined, { sensitivity: "base", numeric: true }));
  s.select.replaceChildren(
    el("option", { value: "", text: t("ui.activity.page.all_projects") }),
    ...sorted.map((project) => el("option", { value: project.id, text: project.name })),
  );
  s.select.value = s.projects.some((project) => project.id === s.choice.project) ? s.choice.project : "";
}

/**
 * Read the list again while the page is visible (not the versions, which change only with a learn).
 * @param {Object} s - the state of the page.
 */
function tick(s) {
  if (document.visibilityState === "visible" && s.choice.show !== "versions") {
    drawList(s, true);
  }
}

/**
 * Show the Activity page.
 * @param {HTMLElement} root - the view with the markup of `<template id="view-activity">`.
 * @returns {Function} stops the poll when the person leaves the page.
 */
export function showActivityPage(root) {
  const s = {
    choice: readChoice(window.location.hash),
    projects: [],
    chips: root.querySelector("#activity-page-filters"),
    select: root.querySelector("#activity-page-project"),
    list: root.querySelector("#activity-page-list"),
    pager: root.querySelector("#activity-pager"),
    range: root.querySelector("#activity-page-range"),
    first: root.querySelector("#activity-page-first"),
    prev: root.querySelector("#activity-page-prev"),
    next: root.querySelector("#activity-page-next"),
    last: root.querySelector("#activity-page-last"),
    lastPage: 1,
  };
  s.chips.replaceChildren(...Object.keys(FILTERS).map((name) => el("button", { type: "button", class: "chip", "data-activity-filter": name, text: t(FILTER_TEXTS[name]), onclick: () => choose(s, { show: name }) })));
  s.select.addEventListener("change", () => choose(s, { project: s.select.value }));
  s.prev.addEventListener("click", () => choose(s, { page: s.choice.page - 1 }));
  s.next.addEventListener("click", () => choose(s, { page: s.choice.page + 1 }));
  s.first.addEventListener("click", () => choose(s, { page: 1 }));
  s.last.addEventListener("click", () => choose(s, { page: s.lastPage }));
  fillProjects(s);
  showMessage(s, "ui.loading");
  api("/api/projects", { quiet: true })
    .then((listing) => {
      s.projects = listing.projects;
      rememberNames(listing.projects);
      fillProjects(s);
    })
    .catch(() => {})
    .finally(() => drawList(s));
  const timer = window.setInterval(() => tick(s), EVERY_MS);
  return () => window.clearInterval(timer);
}
