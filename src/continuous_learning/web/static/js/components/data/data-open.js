/**
 * Opening the Data page: the task a link asked for, the first read of the counts and the images, the import or
 * export that is still running (or the last result), and the dialogs a link asked to open.
 * @module components/data/data-open
 */

import { readSetting, writeSetting } from "../../shell/store.js";
import { takeRequestedTask } from "../../shell/image-filter.js";
import { t } from "../../shell/i18n.js";
import { projectJobs } from "../../shell/poll.js";
import { findExports, followExport } from "../export-card.js";
import { findImports, reportOfLast, trackJob } from "../import-session.js";
import { follow, showReport, startImport } from "./data-import.js";
import { paint } from "./data-paint.js";
import { readReview, reserveShare } from "./data-review.js";
import { paintTrash } from "./data-trash.js";
import { COUNTS_RECHECK_MS, dismissedExportKey, dismissedKey, gridScope, landedKey } from "./data-state.js";

/**
 * Show the last export, or follow the one that runs; only the newest result keeps its details open.
 * @param {Object} s - the state of the page.
 * @param {Object[]} jobs - the jobs of the project, newest first.
 */
function showExports(s, jobs) {
  const exports = findExports(jobs);
  if (exports.running) {
    followExport(exports.running, s.exportCard, s.signal);
  } else if (exports.last && exports.last.id !== readSetting(dismissedExportKey(s.project.id), "")) {
    s.exportCard.update(exports.last);
    if (s.shownReport && (exports.last.finished ?? "") > (s.shownReport.report.finished ?? "")) {  // only the newest result is open
      showReport(s, s.shownReport.report, s.shownReport.skipped, true);
    }
  }
}

/**
 * Open on the images the first time the page is opened after an import ended (the tab of the last visit, Tasks or
 * Curation, would hide what was just added). The choice is made once per import; the tab chosen after that stays, and
 * a tab the address names (a link) is kept.
 * @param {Object} s - the state of the page.
 * @param {Object} last - the import job that ended last.
 */
function landOnImages(s, last) {
  if (last.id === readSetting(landedKey(s.project.id), "")) {
    return;
  }
  writeSetting(landedKey(s.project.id), last.id);
  if (s.tab !== "images" && s.scope.task === null && !s.tabRouted) {
    s.tab = "images";
    paint(s);
  }
}

/**
 * Find the import and the export that are running or that ended last, and show them.
 * @param {Object} s - the state of the page.
 * @returns {Promise<boolean>} false when the person left the page meanwhile.
 */
async function findJobs(s) {
  try {
    const jobs = await (s.jobs ?? projectJobs(s.project.id));
    if (s.signal.aborted) {
      return false;
    }
    const { running, last, finished } = findImports(jobs);
    if (running) {
      follow(s, trackJob(running, { onChange: s.progress.update, signal: s.signal }));
    } else if (last && last.id !== readSetting(dismissedKey(s.project.id), "")) {
      showReport(s, reportOfLast(last, finished));
      landOnImages(s, last);
    }
    showExports(s, jobs);
  } catch (error) {
    /* without the job list the page still works; a running import is found at the next visit */
  }
  return true;
}

/**
 * Open the page: read what it shows and what is running, and do what a link asked for.
 * @param {Object} s - the state of the page.
 * @returns {Promise<void>} resolves when the first page of images (or the running import) is shown.
 */
export async function openPage(s) {
  const wanted = takeRequestedTask(s.project.id);
  if (wanted !== null) {
    s.scope = { task: wanted, job: null };
    s.tab = "images";
  }
  if (s.scope.task !== null) {  // asked by the Tasks panel, a link or a reload
    s.taskPanel.setViewing(s.scope);
    s.scopeBar.set(s.scope);
    s.grid.setScope(gridScope(s, s.scope));
  }
  s.inLabel.textContent = t("ui.review.in_label");
  window.addEventListener("focus", () => readReview(s), { signal: s.signal });  // another tab may have reviewed
  readReview(s);
  paintTrash(s);
  paint(s);
  const firstPage = s.scope.task === null ? s.grid.reload(s.filter) : Promise.resolve();
  s.taskPanel.reload();
  if (!(await findJobs(s))) {
    return;
  }
  if (s.importAsked && s.session === null) {
    startImport(s, s.importAsked);
  }
  if (s.reserveAsked) {
    reserveShare(s);
  }
  await firstPage;
  // a page that was just left (the Label workspace) may still be saving: read the counts once more
  setTimeout(() => (s.signal.aborted ? undefined : s.taskPanel.reload()), COUNTS_RECHECK_MS);
}
