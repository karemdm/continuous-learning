/**
 * What narrows the list of the Data page, and which tab shows: the scope (the whole project, a task or a job), the
 * tab, the image ids of a link or of a search by text, the file name search and the reference toggle.
 * @module components/data/data-scope
 */

import { writeSetting } from "../../shell/store.js";
import { KEPT_SELECTION, routeWithIds } from "../ids-chip.js";
import { readRegions } from "../curation/map-api.js";
import { WHOLE, readTaskJobs } from "../scope-bar.js";
import { paint } from "./data-paint.js";
import { readReview } from "./data-review.js";
import { SHOW_REFERENCE_KEY, gridScope, routeWithSearch, tabKey } from "./data-state.js";

/**
 * Read the images and the name of the saved region the address names (or of the selection Curation keeps), for the
 * chip and the counts (the grid asks the server with the region itself, whatever its size). A region that was
 * deleted clears the filter; when the regions cannot be read the grid still shows the region, without the chip.
 * @param {Object} s - the state of the page (`region`).
 * @returns {Promise<void>} resolves when the chip shows them.
 */
export async function readRegionIds(s) {
  const answer = await readRegions(s.project.id).catch(() => null);
  if (answer === null || s.signal.aborted) {
    return;
  }
  const kept = s.region === KEPT_SELECTION;
  const region = kept ? answer.selection : answer.regions.find((item) => item.id === s.region);
  if (!region) {
    setIds(s, []);
    return;
  }
  const excluded = new Set(region.excluded);
  s.ids = region.ids.filter((id) => !excluded.has(id));
  s.idsChip.set(s.ids, s.idsText, { name: kept ? null : region.name });
  paint(s);
}

/**
 * Cut the list to some image ids (or to all the images again with none), keep them in the address and ask the grid.
 * @param {Object} s - the state of the page.
 * @param {string[]} next - the ids (best first for a search by text: the grid keeps their order).
 * @param {string} [text] - the text of the search by text that gave them ("" for a link, or to clear).
 */
export function setIds(s, next, text = "") {
  s.ids = next;
  s.region = "";
  s.idsText = next.length > 0 ? text : "";
  if (text === "") {
    s.textSearch?.reset();  // the filter of a search went: its box is empty again
  }
  window.history.replaceState(null, "", routeWithIds(window.location.hash, s.ids, s.idsText));
  s.idsChip.set(s.ids, s.idsText);
  paint(s);
  s.grid.setScope(gridScope(s, s.scope));
}

/**
 * Take the text of the file name search and ask the grid again.
 * @param {Object} s - the state of the page.
 * @param {string} text - what the person typed ("" is no search).
 */
export function onSearch(s, text) {
  s.nameText = text;
  const next = routeWithSearch(window.location.hash, text);
  if (next !== window.location.hash) {
    window.history.pushState(null, "", next);  // a new step, as the order: Back goes to the search before
  }
  paint(s);
  s.grid.setScope(gridScope(s, s.scope));
}

/**
 * Take the reference toggle: remember it and ask the grid again.
 * @param {Object} s - the state of the page.
 * @param {boolean} on - true when the person wants to see the reference labels.
 */
export function onReferenceToggle(s, on) {
  s.showReference = on;
  writeSetting(SHOW_REFERENCE_KEY, on ? "on" : "off");
  s.grid.setScope(gridScope(s, s.scope));
}

/**
 * Choose the tab to show (Tasks, Images, Curation or Map) and remember it for the project.
 * @param {Object} s - the state of the page.
 * @param {string} next - "tasks", "images", "curation" or "map".
 */
export function showTab(s, next) {
  s.tab = next;
  writeSetting(tabKey(s.project.id), next);
  paint(s);
}

/**
 * Show the images of the whole project, of a task or of one job in the grid, with the selects and the Tasks panel
 * agreeing.
 * @param {Object} s - the state of the page.
 * @param {{task: number|null, job: number|null}} next - the scope.
 * @param {boolean} reveal - bring the grid into view (a "Show images" button was pressed).
 * @param {boolean} [setSelects=true] - write the scope in the selects too (false when they are the source).
 */
export function showScope(s, next, reveal, setSelects = true) {
  s.scope = next;
  s.taskPanel.setViewing(next);
  paint(s);
  if (setSelects) {
    s.scopeBar.set(next);
  }
  s.grid.setScope(gridScope(s, next));
  readReview(s);
  if (reveal) {
    showTab(s, "images");  // "Show images" of a task or job: the grid is in the Images tab
  }
}

/**
 * Read the jobs of a task for the scope bar or the Tasks panel. Until the first tasks are known (the page is opening),
 * a read is shared: the second of the two to ask for a task takes the answer of the first, so the jobs of a task are
 * read once per load. Later reads are always new (the images or jobs of a task may have changed).
 * @param {Object} s - the state of the page (`openingJobs`).
 * @param {number} task - the task.
 * @returns {Promise<Object>} the answer of the jobs route.
 */
export function readJobsOnce(s, task) {
  const shared = s.openingJobs?.get(task);
  if (shared) {
    s.openingJobs.delete(task);
    return shared;
  }
  const read = readTaskJobs(s.project.id, s.project.type, task);
  s.openingJobs?.set(task, read);
  return read;
}

/**
 * Take the tasks the Tasks panel read: the header counts them, and a task that is gone (deleted) leaves the scope.
 * @param {Object} s - the state of the page.
 * @param {Object[]} next - the tasks.
 */
export function onTasks(s, next) {
  s.tasks = next;
  s.tasksKnown = true;
  s.tasksStale = false;
  if (s.scopeBar.setTasks(next)) {
    showScope(s, WHOLE, false);  // the task of the grid is gone (deleted)
  }
  s.openingJobs = null;  // the scope bar took the read of the Tasks panel (above): later reads are new
  paint(s);
}
