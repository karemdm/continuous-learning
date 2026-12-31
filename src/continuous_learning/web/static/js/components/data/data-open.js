/**
 * Opening the Data page: the task a link asked for, the first read of the counts and the images, the import or
 * export that is still running (or the last result), and the dialogs a link asked to open.
 * @module components/data/data-open
 */

import { writeMark, wroteSince } from "../../shell/api.js";
import { readSetting, writeSetting } from "../../shell/store.js";
import { takeRequestedTask } from "../../shell/image-filter.js";
import { t } from "../../shell/i18n.js";
import { projectJobs } from "../../shell/poll.js";
import { findExports, followExport } from "../export-card.js";
import { findImports, readReportOfLast, trackJob } from "../import-session.js";
import { follow, showReport, startImport } from "./data-import.js";
import { paint } from "./data-paint.js";
import { readReview, reserveShare } from "./data-review.js";
import { paintTrash } from "./data-trash.js";
import { COUNTS_RECHECK_MS, dismissedExportKey, dismissedKey, gridScope, landedKey } from "./data-state.js";

/** How long after it ended the report of an import is shown when the page opens (ms); after that it lives in Activity. */
const REPORT_MS = 60 * 60 * 1000;

/**
 * Tell whether an import ended recently enough for its report to be news: one from days ago is not shown again.
 * @param {{finished: string|null}} job - the import job.
 * @returns {boolean} true when it ended within the hour (or has no end time).
 */
function endedRecently(job) {
  const ended = Date.parse(job.finished ?? "");
  return Number.isNaN(ended) || Date.now() - ended < REPORT_MS;
}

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
    s.importsMark = importsMark({ running, last });
    if (running) {
      follow(s, trackJob(running, { onChange: s.progress.update, signal: s.signal }));
    } else if (last && last.id !== readSetting(dismissedKey(s.project.id), "") && endedRecently(last)) {
      const report = await readReportOfLast(last, finished);
      if (s.signal.aborted) {
        return false;
      }
      showReport(s, report);
      landOnImages(s, last);
    }
    showExports(s, jobs);
  } catch (error) {
    /* without the job list the page still works; a running import is found at the next visit */
  }
  return true;
}

/**
 * Give the mark of the imports of a project: the one running and the one that ended last.
 * @param {{running: Object|null, last: Object|null}} imports - see `findImports`.
 * @returns {string} the mark; it changes when an import starts or ends.
 */
function importsMark({ running, last }) {
  return `${running?.id ?? ""}|${last?.id ?? ""}`;
}

/**
 * Show an import that another tab or the command line started or finished while the page is open: follow the one
 * that runs, or show the one that ended with its report, its tasks and its images, as a reload would.
 * @param {Object} s - the state of the page.
 * @returns {Promise<void>} resolves when the import is followed or shown (at once when nothing changed).
 */
async function followOtherImports(s) {
  let jobs;
  try {
    jobs = await projectJobs(s.project.id, true);
  } catch (error) {
    return;  // the next reading of the queue tries again
  }
  const found = findImports(jobs);
  const seen = s.importsMark;
  s.importsMark = importsMark(found);
  if (s.signal.aborted || s.session !== null || seen === null || seen === s.importsMark) {
    return;  // the page follows its own import, or only takes the mark after one
  }
  if (found.running) {
    follow(s, trackJob(found.running, { onChange: s.progress.update, signal: s.signal }));
  } else if (found.last) {
    follow(s, { finished: readReportOfLast(found.last, found.finished) });
  }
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
  // another tab or the command line may import: the activity reads the queue every few seconds
  document.addEventListener("cl:queue", () => followOtherImports(s), { signal: s.signal });
  readReview(s);
  paintTrash(s);
  paint(s);
  const firstPage = s.scope.task === null ? s.grid.reload(s.filter) : Promise.resolve();
  const writes = writeMark();
  s.taskPanel.reload(s.openingTasks);  // the tasks the page read to open, not read again
  s.openingTasks = null;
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
  // a page that was just left (the Label workspace) may still be saving: read the counts once more if it did
  setTimeout(() => (s.signal.aborted || !wroteSince(writes) ? undefined : s.taskPanel.reload()), COUNTS_RECHECK_MS);
}
