/**
 * The Activity page (`#/activity`): every job of the queue and its history, a page at a time, with the chips of the
 * top-bar panel (All, Running, Done, Failed or canceled, Versions) and a project filter. The rows are the ones of the
 * panel (`shell/activity.js`): what and which step, the project, the state and time, and a link to where each job shows;
 * a job that runs or waits also has its progress bar, the time left and Cancel, as in the panel. Clear finished jobs
 * takes the done, failed and canceled ones of the chosen project out of the history (`DELETE /api/jobs`).
 *
 * The jobs come from `GET /api/jobs` with `limit`, `offset`, `state` and `project`, so a long history is read one page
 * at a time, and `actions`: the running and waiting jobs first, then the ended ones by the time they ended, one row
 * per action (the embedding a learning reads first is in the row of the learning); the page is read again every few seconds while it is visible and a job on it runs or waits, and five times slower
 * while none does. The chip Versions lists the history of the
 * versions of the chosen project (`GET /api/projects/{id}/version-history`), cut into pages here. The chip, the
 * project and the page are kept in the address (`?show=done&project=p0001&page=2`), so Back and a reload keep them.
 * @module pages/activity
 */

import { eventRow } from "../shell/activity-versions.js";
import { ACTIVE, FILTERS, FILTER_TEXTS, endedRow, liveRow, projectOf, readTrashedNames, rememberNames } from "../shell/activity.js";
import { api } from "../shell/api.js";
import { el } from "../shell/dom.js";
import { t } from "../shell/i18n.js";
import { createPager } from "../shell/pager.js";
import { readQuery } from "../shell/routes.js";
import { showToast } from "../shell/toast.js";

/** The rows of one page. */
export const PAGE_SIZE = 25;
const EVERY_MS = 3000;
const IDLE_EVERY = 5;  // while nothing on the page runs or waits, read once in this many ticks
const CLEARABLE = ["all", "done", "failed"];  // the chips whose rows can be finished jobs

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
  query.set("actions", "true");  // one row per action, by the time each ended
  query.set("hide_internal", "true");  // not the checks the app starts by itself, unless they failed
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
 * Draw the pager: the range shown and the buttons (First, Previous, Next, Last), off at the ends; kept on a page past
 * the end so the person can go back.
 * @param {Object} s - the state of the page.
 * @param {number} shown - the rows on this page.
 * @param {number} total - the rows in all.
 */
function drawPager(s, shown, total) {
  s.lastPage = Math.max(1, Math.ceil(total / PAGE_SIZE));
  s.pager.paint((s.choice.page - 1) * PAGE_SIZE, shown, total);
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
 * Read the projects again when a job names one the page does not know (made after the page opened), once per id.
 * @param {Object} s - the state of the page.
 * @param {Array<Object>} jobs - the jobs about to be drawn.
 * @returns {Promise<void>} resolves when the names and the project filter are up to date (a failed read leaves them).
 */
async function learnNewProjects(s, jobs) {
  const unknown = jobs.map(projectOf).filter((id) => id && !s.known.has(id));
  if (unknown.length === 0) {
    return;
  }
  unknown.forEach((id) => s.known.add(id));
  try {
    s.projects = (await api("/api/projects", { quiet: true })).projects;
  } catch (error) {
    return;
  }
  rememberNames(s.projects);
  fillProjects(s);
  try {
    await readTrashedNames(unknown);
  } catch (error) {
    return;
  }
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
  await learnNewProjects(s, answer.jobs);
  if (asked !== choiceHref(s.choice) || !s.list.isConnected) {
    return;
  }
  s.busy = answer.jobs.some((job) => ACTIVE.includes(job.state));
  s.list.replaceChildren(...answer.jobs.map((job) => (ACTIVE.includes(job.state) ? liveRow(job, () => drawJobs(s, true)) : endedRow(job, () => drawJobs(s, true)))));
  s.clear.disabled = answer.jobs.length === 0;  // nothing to clear in an empty list
  if (answer.jobs.length === 0) showMessage(s, emptyText(s.choice));
  drawPager(s, answer.jobs.length, answer.total ?? answer.jobs.length);
}

/**
 * The text of an empty list: All of every project has no job yet, Running and queued has nothing running.
 * @param {{show: string, project: string}} choice - the chip and the project.
 * @returns {string} the key of the text.
 */
export function emptyText(choice) {
  if (choice.project) return "ui.activity.none_here";
  if (choice.show === "all") return "ui.activity.page.none";
  return choice.show === "active" ? "ui.activity.none" : "ui.activity.none_here";
}

/**
 * Clear the finished jobs of the chosen project (of every project when none is chosen), as `jobs clear` does.
 * @param {Object} s - the state of the page.
 * @returns {Promise<void>} resolves when the list is drawn again.
 */
async function clearFinished(s) {
  const query = s.choice.project ? `?${new URLSearchParams({ project: s.choice.project })}` : "";
  const { removed } = await api(`/api/jobs${query}`, { method: "DELETE" });
  showToast(t(removed.length === 1 ? "ui.activity.page.cleared.one" : "ui.activity.page.cleared.other", { count: removed.length }), { kind: "ok" });
  choose(s, {});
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
  s.clear.hidden = !CLEARABLE.includes(s.choice.show);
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
  s.ticks += 1;
  if (!s.busy && s.ticks % IDLE_EVERY !== 0) {
    return;  // nothing runs or waits: the list is read slowly
  }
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
    known: new Set(),  // the project ids the names were read for, so an unknown one is read once
    chips: root.querySelector("#activity-page-filters"),
    select: root.querySelector("#activity-page-project"),
    list: root.querySelector("#activity-page-list"),
    clear: root.querySelector("#activity-page-clear"),
    lastPage: 1,
    busy: true,  // a job of the page runs or waits (true until the first read says otherwise)
    ticks: 0,
  };
  s.pager = createPager({
    labelKey: "ui.activity.page.pages",
    onStep: (step) => choose(s, { page: s.choice.page + step }),
    onEnd: (end) => choose(s, { page: end === "first" ? 1 : s.lastPage }),
  });
  root.querySelector(".activity-page-card").append(s.pager.element);
  s.chips.replaceChildren(...Object.keys(FILTERS).map((name) => el("button", { type: "button", class: "chip", "data-activity-filter": name, text: t(FILTER_TEXTS[name]), onclick: () => choose(s, { show: name }) })));
  s.clear.addEventListener("click", () => clearFinished(s));
  s.select.addEventListener("change", () => choose(s, { project: s.select.value }));
  fillProjects(s);
  showMessage(s, "ui.loading");
  api("/api/projects", { quiet: true })
    .then((listing) => {
      s.projects = listing.projects;
      listing.projects.forEach((project) => s.known.add(project.id));
      rememberNames(listing.projects);
      fillProjects(s);
    })
    .catch(() => {})
    .finally(() => drawList(s));
  const timer = window.setInterval(() => tick(s), EVERY_MS);
  return () => window.clearInterval(timer);
}
