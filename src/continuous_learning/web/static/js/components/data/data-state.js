/**
 * The state of the Data page: one object, built once by `createState`, that every module of the page reads and writes
 * (`data-paint.js`, `data-scope.js`, `data-review.js`, `data-import.js`, `data-menus.js`, `data-selection.js`,
 * `data-build.js`, `data-controls.js`, `data-drop.js`, `data-open.js` and `data-views.js`), and the constants they share.
 * @module components/data/data-state
 */

import { ALL, classIdsFromRoute, keepClassesInRoute, keepSegmentInRoute, segmentFromRoute, takeRequestedFilter } from "../../shell/image-filter.js";
import { readQuery, withQueryKey } from "../../shell/routes.js";
import { readSetting } from "../../shell/store.js";
import { idsFromRoute, idsQuery, regionFromRoute, textFromRoute } from "../ids-chip.js";
import { SEARCH_MAX, searchQuery } from "../image-search.js";
import { NO_MARKS, markQuery } from "../image-flags.js";
import { NO_TAGS, tagQuery } from "../tag-filter.js";
import { WHOLE, scopeQuery } from "../scope-bar.js";

export const SIZE_KEY = "thumb_size";
export const SIZES = [6, 8, 12];  // small, medium and large thumbnails (rem)
export const TAB_KEY = "data_tab";
/** The tabs of Data, in order; the address names the open one with `?tab=` (none for Images). */
const DATA_TABS = ["images", "curation", "map", "tasks"];

/**
 * Give the key the tab of Data (Tasks, Images, Curation or Map) is remembered under: one per project, so a project never
 * opened in Data starts on Images.
 * @param {string} projectId - the project.
 * @returns {string} the key of the setting.
 */
export function tabKey(projectId) {
  return `${TAB_KEY}_${projectId}`;
}

/**
 * Choose the tab the page opens on: the one the address names (`?tab=curation` of a link or a reload), else the one
 * the person left last in this project, else Images.
 * @param {string} hash - `window.location.hash`.
 * @param {string} saved - the tab remembered for the project ("" when none).
 * @param {boolean} [scoped] - the address names a task or job: the images are its tab unless the address names another.
 * @returns {string} one of `DATA_TABS`.
 */
export function tabFromRoute(hash, saved, scoped = false) {
  const asked = readQuery(hash).tab;
  return [asked, scoped ? "images" : saved].find((tab) => DATA_TABS.includes(tab)) ?? "images";
}

/**
 * Give the address of Data with the tab open in it: Images, the first tab, leaves `?tab=` out.
 * @param {string} hash - `window.location.hash`.
 * @param {string} tab - the open tab.
 * @returns {string} the address.
 */
export function routeWithTab(hash, tab) {
  return withQueryKey(hash, "tab", tab === "images" ? "" : tab);
}

/**
 * Give the address of Data with the task or job shown in it (`?task=2&job=3`); the whole project leaves both out.
 * @param {string} hash - `window.location.hash`.
 * @param {{task: number|null, job: number|null}} scope - the scope shown.
 * @returns {string} the address.
 */
export function routeWithScope(hash, scope) {
  const query = scopeQuery(scope);
  return withQueryKey(withQueryKey(hash, "task", query.task ?? ""), "job", query.job ?? "");
}

/**
 * Read the task and the job of an address of Data (a job needs its task; anything that is not a whole number
 * from 1 on is left out).
 * @param {string} hash - `window.location.hash`.
 * @returns {{task: number|null, job: number|null}} the scope, the whole project when the address names none.
 */
export function scopeFromRoute(hash) {
  const { task, job } = readQuery(hash);
  const number = (text) => (/^[1-9]\d*$/.test(text ?? "") ? Number(text) : null);
  const found = number(task);
  return found === null ? WHOLE : { task: found, job: number(job) };
}

/**
 * Give the key of the last import whose images the page opened on, one per project: with one key for every project,
 * going back and forth between two projects would open each on Images again.
 * @param {string} projectId - the project.
 * @returns {string} the key of the setting.
 */
export function landedKey(projectId) {
  return `${LANDED_KEY}_${projectId}`;
}
/** What the grid can be sorted by (`order_by` of the images list): date added, file name, image size, file size. */
const SORT_KEYS = ["added", "name", "pixels", "bytes"];

/** The default order: date added, oldest first (the import order). */
const DEFAULT_ORDER = { key: "added", descending: false };

/**
 * Read the order of the grid from the address (`?sort=name&dir=desc`).
 * @param {string} hash - `window.location.hash`.
 * @returns {{key: string, descending: boolean}} the order; date added, oldest first, when the address keeps none.
 */
export function orderFromRoute(hash) {
  const query = readQuery(hash);
  return { key: SORT_KEYS.includes(query.sort) ? query.sort : DEFAULT_ORDER.key, descending: query.dir === "desc" };
}

/**
 * Give the address that keeps an order of the grid.
 * @param {string} hash - `window.location.hash`.
 * @param {{key: string, descending: boolean}} order - the order.
 * @returns {string} the same address with `sort` and `dir` set, or without them for the default.
 */
export function routeWithOrder(hash, order) {
  const sorted = withQueryKey(hash, "sort", order.key === DEFAULT_ORDER.key ? "" : order.key);
  return withQueryKey(sorted, "dir", order.descending ? "desc" : "");
}

/**
 * Give the query parameters that ask the server for an order of the grid.
 * @param {{key: string, descending: boolean}} order - the order.
 * @returns {Object<string, string>} `{order_by, descending}`, or nothing for the default (the list keeps its order).
 */
export function orderQuery(order) {
  const plain = order.key === DEFAULT_ORDER.key && !order.descending;
  return plain ? {} : { order_by: order.key, descending: String(order.descending) };
}

/**
 * Read the file name search from the address (`?q=red`).
 * @param {string} hash - `window.location.hash`.
 * @returns {string} the text, trimmed and cut to the longest the server takes; "" when the address keeps none.
 */
export function searchFromRoute(hash) {
  return (readQuery(hash).q ?? "").trim().slice(0, SEARCH_MAX);
}

/**
 * Give the address that keeps the file name search.
 * @param {string} hash - `window.location.hash`.
 * @param {string} text - what the grid is searched for ("" is no search).
 * @returns {string} the same address with `q` set, or without it for no search.
 */
export function routeWithSearch(hash, text) {
  return withQueryKey(hash, "q", text.trim());
}

export const DISMISSED_KEY = "dismissed_import";
const LANDED_KEY = "landed_import";  // the last import whose images the page already opened on
const DISMISSED_EXPORT_KEY = "dismissed_export";

/**
 * Give the key of the last import report the person dismissed, one per project: with one key for every project, a
 * report dismissed in one project would show again when the other was opened in between.
 * @param {string} projectId - the project.
 * @returns {string} the key of the setting.
 */
export function dismissedKey(projectId) {
  return `${DISMISSED_KEY}_${projectId}`;
}

/**
 * Give the key of the last export report the person dismissed, one per project.
 * @param {string} projectId - the project.
 * @returns {string} the key of the setting.
 */
export function dismissedExportKey(projectId) {
  return `${DISMISSED_EXPORT_KEY}_${projectId}`;
}
/** How long after the page opens the counts of the header are read once more (a save of the page before may land late). */
export const COUNTS_RECHECK_MS = 1500;
export const SHOW_REFERENCE_KEY = "show_reference";  // off by default: seeing the answers would bias the person
/** The kinds of filter that are a segment of the review filter (or a state of the labeled images). */
export const FILTER_SEGMENTS = new Set(["to_label", "review", "labeled", "status"]);
/** On a phone the segments sit in the panel of the filters as well (see data.css). */
export const PHONE = "(max-width: 767px)";

/**
 * Read a flag a link put in the address (Evaluate asks for the import dialog, a "Keep some" link for the reserve
 * dialog) and take it out of the address, so it fires once.
 * @param {string} key - the name of the query parameter.
 * @param {string} value - the value that means "asked".
 * @returns {boolean} true when the link asked for it.
 */
function takeFlag(key, value) {
  const asked = readQuery(window.location.hash)[key] === value;
  if (asked) {
    window.history.replaceState(null, "", withQueryKey(window.location.hash, key, ""));
  }
  return asked;
}

/**
 * Make the state of the Data page: what the person looks at (the filter, the scope, the tab, the ids and the name
 * search) and, as `null` until the build steps make them, the widgets of the page. Every module of the page takes
 * this object as its first argument; nothing else is shared.
 * @param {Object} options - what the page gives.
 * @param {HTMLElement} options.root - the page (the cloned `view-data` template).
 * @param {Object} options.project - the project, with the annotation type worked on and its classes.
 * @param {AbortSignal} options.signal - aborted when the person leaves the page.
 * @returns {Object} the state; `q(selector)` finds an element of the page.
 */
export function createState({ root, project, signal }) {
  const classes = project.classes ?? [];
  const asked = takeRequestedFilter(project.id);  // "Show these images" of the class panel
  const importAsked = ["labeled", "folder"].find((kind) => takeFlag("import", kind)) ?? null;  // `?import=folder` of the Overview, `?import=labeled` of Evaluate
  const reserveAsked = takeFlag("reserve", "1");
  const notesAsked = takeFlag("notes", "1") || Boolean(asked?.marks?.notes);  // `?notes=1` or the row "Open notes" of Overview
  const routed = classIdsFromRoute(window.location.hash, classes);  // `?class=c001,c004`: the view of a link or a reload
  const segment = segmentFromRoute(window.location.hash);  // `?segment=review`: Back to a segment, or a reload
  const fromClasses = routed.length > 0 ? { kind: "class", classIds: routed } : ALL;
  const fromRoute = segment === null ? fromClasses : { kind: segment, classIds: routed, level: null, includeReference: false };
  const scope = scopeFromRoute(window.location.hash);
  const filter = asked !== null && (FILTER_SEGMENTS.has(asked.kind) || asked.classIds.some((id) => classes.some((item) => item.id === id))) ? asked : fromRoute;
  keepSegmentInRoute(filter, false);
  keepClassesInRoute(filter, classes);
  return {
    root,
    project,
    signal,
    q: (selector) => root.querySelector(selector),
    importButtons: [...root.querySelectorAll("[data-import]")],
    importAsked,
    reserveAsked,
    classes,
    filter,
    review: null,
    currentModel: null,  // the number of the model the suggestions come from, null while there is none
    scope,  // `?task=2&job=3`: the images of a task or job, kept by a link or a reload
    ids: idsFromRoute(window.location.hash),  // `?ids=i001,i002`: the images of a link (the version card of an anomaly model)
    region: regionFromRoute(window.location.hash),  // `?region=r3`: a selection of Curation too long for the address; `ids` holds its images once read
    idsText: textFromRoute(window.location.hash),  // `&text=red flower`: the search by text that gave the ids, best first ("" for a link)
    order: orderFromRoute(window.location.hash),  // `?sort=name&dir=desc`: the order of the grid, kept by Back and a reload
    tags: NO_TAGS,  // the tags the list is filtered by (`{names, mode}`)
    marks: { ...NO_MARKS, ...(asked?.marks ?? {}), issues: takeFlag("issues", "1"), notes: notesAsked },  // the flag, check, geometry issues and open notes the list is filtered by; a count of Overview or Evaluate, an import report (`?issues=1`) or a link (`?notes=1`) asks for one
    markCounts: null,  // how many images are flagged, checked and not checked, as last read
    markChips: null,
    issuesChip: null,  // the chip "Geometry issues (n)", on a type of boxes or of polygons and masks
    issueCount: undefined,  // how many images have a geometry issue, as last read
    nameText: searchFromRoute(window.location.hash),  // `?q=red`: what the file name search applies ("" is no search), kept by Back and a reload
    tab: asked === null && !reserveAsked ? tabFromRoute(window.location.hash, readSetting(tabKey(project.id), ""), scope.task !== null) : "images",  // a filter asked by a link shows the images it keeps; "Keep some" shows the images it draws from
    tabRouted: DATA_TABS.includes(readQuery(window.location.hash).tab),  // a link named the tab: an ended import does not move to Images
    projectImages: 0,  // images of the project (kept while no filter or scope narrows the list)
    showReference: readSetting(SHOW_REFERENCE_KEY, "off") === "on",
    tasks: [],
    openingTasks: null,  // the answer of GET .../tasks the page read to open, for the first drawing of the Tasks panel
    tasksStale: false,  // images were removed and the tasks are being read again (their labeled counts are old)
    tasksKnown: false,  // the tasks have been fetched (before that the header would say "0 tasks")
    openingJobs: new Map(),  // task id -> the read of its jobs, shared while the page opens (see readJobsOnce)
    session: null,
    importsMark: null,  // the import running and the one that ended last, as last read (null: take it at the next read)
    info: { total: 0, loaded: 0, selected: 0, hasMore: false, loading: true, failed: false },
    shownReport: null,
    settled: false,  // the first answer of the grid has arrived
    dropDepth: 0,
    sizeButtons: [],
    fileInput: null,
    progress: null,
    grid: null,
    exportCard: null,
    scopeBar: null,
    imageSearch: null,
    textSearch: null,
    search: null,
    idsChip: null,
    taskPanel: null,
    referenceBar: null,  // the line about the images kept to measure, once it is made
    filters: null,  // the filter bar, once it is made (the grid can report before)
    reviewFilter: null,
    legend: null,
    tagFilter: null,
    views: [],  // the views of the project (filters saved with a name), as last read
    viewId: null,  // the view applied, while the page shows its filters
    viewWanted: null,  // the view the address names, until the views are read
    viewsButton: null,
    viewsLabel: null,
    viewsPanel: null,
    viewsPopover: null,
    inLabel: null,
    learn: null,
  };
}

/**
 * Give the query parameter that asks the server for the class of the reference labels, only when the person
 * switched them on.
 * @param {Object} s - the state of the page.
 * @returns {Object<string, string>} `{show_reference: "true"}` or nothing.
 */
export function referenceQuery(s) {
  return s.showReference ? { show_reference: "true" } : {};
}

/**
 * Give the query parameters the grid asks the server with: the type, the task and job, the reference toggle, the
 * file name search, the ids, the tags, the flag and check, and the order.
 * @param {Object} s - the state of the page.
 * @param {{task: number|null, job: number|null}} part - the task and job to show.
 * @returns {Object<string, string|string[]>} the parameters.
 */
export function gridScope(s, part) {
  return { type: s.project.type, ...scopeQuery(part), ...referenceQuery(s), ...searchQuery(s.nameText), ...idsQuery(s.ids, s.region), ...tagQuery(s.tags), ...markQuery(s.marks), ...orderQuery(s.order) };
}
