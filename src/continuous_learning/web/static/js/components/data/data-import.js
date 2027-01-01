/**
 * The imports of the Data page: the three ways to add images, the upload of files chosen or dropped, following a
 * running import until it ends and the report card that shows how it went.
 * @module components/data/data-import
 */

import { t } from "../../shell/i18n.js";
import { writeSetting } from "../../shell/store.js";
import { showToast } from "../../shell/toast.js";
import { BOX_TYPES, SHAPE_TYPES, loadTypes, offersMasks } from "../../shell/types.js";
import { openBoxesImport, openShapesImport } from "../boxes/boxes-dialog.js";
import { mayHoldMasks } from "../dropped-files.js";
import { folderDialog } from "../folder-dialog.js";
import { createImportReport } from "../import-report.js";
import { trackJob, uploadFiles } from "../import-session.js";
import { openLabeledImport } from "../labeled-dialog.js";
import { addFilesDialog } from "../task-dialogs.js";
import { videoDialog } from "../video-dialog.js";
import { readCounts } from "./data-flags.js";
import { offerPairedMasks } from "./data-masks.js";
import { paint, setBusy } from "./data-paint.js";
import { readReview } from "./data-review.js";
import { showTab } from "./data-scope.js";
import { showNewestFirst } from "./data-sort.js";
import { dismissedKey, landedKey } from "./data-state.js";

/**
 * Remember, when the person leaves the page, which import report was on screen: it is not there again at the next
 * visit (a reload keeps it).
 * @param {Object} s - the state of the page.
 */
export function rememberReport(s) {
  s.signal.addEventListener("abort", () => {
    if (s.shownReport?.report.jobId) {
      writeSetting(dismissedKey(s.project.id), s.shownReport.report.jobId);
    }
  }, { once: true });
}

/**
 * Close the report card of an import and remember that it was dismissed.
 * @param {Object} s - the state of the page.
 * @param {Object} report - the report.
 */
function dismissReport(s, report) {
  if (report.jobId) {
    writeSetting(dismissedKey(s.project.id), report.jobId);
  }
  showReport(s, null);
}

/**
 * Close the report of the last import when the person starts something else (a learning): left there, it would move
 * to the corner a moment later and read as news about the new work.
 * @param {Object} s - the state of the page.
 */
export function closeImportReport(s) {
  if (s.shownReport) {
    dismissReport(s, s.shownReport.report);
  }
}

/**
 * List the newest images first, so the images of an import lead the grid, and mark and focus them.
 * @param {Object} s - the state of the page.
 * @param {Object} report - the report of the import.
 * @returns {Promise<void>} resolves when they are shown.
 */
async function showNewImages(s, report) {
  await showNewestFirst(s);
  s.grid.markNew(report.started, true);
}

/**
 * Show the report card (or remove it).
 * @param {Object} s - the state of the page.
 * @param {Object|null} report - the report, or null to clear.
 * @param {number} [skipped=0] - files of a dropped folder that were not images.
 * @param {boolean} [collapsed=false] - keep its details closed (a newer result is on screen).
 */
export function showReport(s, report, skipped = 0, collapsed = false) {
  s.shownReport = report === null ? null : { report, skipped, collapsed };
  const holder = s.q("#data-report");
  if (report === null) {
    holder.replaceChildren();
    return;
  }
  holder.replaceChildren(
    createImportReport(report, {
      skipped,
      collapsed,
      onShowNew: () => showNewImages(s, report),
      onDismiss: () => dismissReport(s, report),
    }),
  );
}

/**
 * Read the classes of the project again (an import with classes may have created some) and show them.
 * @param {Object} s - the state of the page.
 * @returns {Promise<void>} resolves when the grid and the filters have them.
 */
async function refreshClasses(s) {
  try {
    const types = await loadTypes(s.project.id);
    s.classes = types.find((item) => item.id === s.project.type)?.classes ?? s.classes;
    s.project.classes = s.classes;
    s.grid.setClasses(s.classes);
    s.outlines.setClasses(s.classes);
    s.filters.setClasses(s.classes);
  } catch (error) {
    /* the old classes stay; the next visit of the page reads them again */
  }
}

/**
 * Show the result of an import that ended: the report, the classes it made, the tasks and the new images.
 * @param {Object} s - the state of the page.
 * @param {Object|null} report - the report, or null when the person left the page.
 * @param {number} skipped - files of a dropped folder that were not images.
 * @returns {Promise<void>} resolves when the page shows everything.
 */
async function finishImport(s, report, skipped) {
  if (report === null) {
    return;  // the person left the page: the import goes on in the app, the page finds it again
  }
  s.session = null;
  s.importsMark = null;  // this import is shown: the next reading of the queue only takes its mark
  if (report.labels?.classes_created?.length > 0 || report.source === "masks") {  // the masks step creates its classes first
    await refreshClasses(s);
  }
  if (report.counts.added > 0 && s.tab !== "images") {
    showTab(s, "images");  // the new images are in the grid, not in Tasks or Curation
  }
  // the progress card stays until every number is read again: no half-updated chips or a Learn button with old reasons
  await Promise.allSettled([s.taskPanel.reload(), s.grid.reload(s.filter), s.referenceBar.reload(), readReview(s), readCounts(s), s.learn.refresh()]);
  s.progress.hide();
  setBusy(s, false);
  if (report.source === "masks") {
    showMasksDone(report);  // a labelling of images already there: no import report
  } else {
    showReport(s, report, skipped);
  }
  if (report.jobId) {
    writeSetting(landedKey(s.project.id), report.jobId);  // this import already opened the images: a later visit keeps its tab
  }
  if (report.counts.added > 0 && s.info.total > report.counts.added) {  // all new = nothing to tell apart
    s.grid.markNew(report.started, false);
  }
  paint(s);
  if (report.counts?.masks > 0) {
    await offerPairedMasks(s.project, (job) => followJob(s, job));  // the masks label nothing until a class is chosen
  }
}

/**
 * Say how the labelling from the paired masks went.
 * @param {Object} report - the report of the job.
 */
function showMasksDone(report) {
  if (report.state !== "done" || !report.labels) {
    showToast(t("ui.pairedmasks.failed"), { kind: "error" });
    return;
  }
  showToast(t("ui.pairedmasks.done", { count: report.labels.set + report.labels.replaced }));
}

/**
 * Follow an import until it ends, then show its report and the new images.
 * @param {Object} s - the state of the page.
 * @param {{finished: Promise<Object|null>, cancel: Function}} run - the running import.
 * @param {number} [skipped=0] - files of a dropped folder that were not images.
 */
export function follow(s, run, skipped = 0) {
  s.session = run;
  setBusy(s, true);
  showReport(s, null);
  paint(s);
  run.finished.then((report) => finishImport(s, report, skipped));
}

/**
 * Send the files once the person gave the name of the task and the images per job.
 * @param {Object} s - the state of the page.
 * @param {File[]} files - the files.
 * @param {number} skipped - files of a dropped folder that were left out because they are not images.
 * @param {{task_name: string|undefined, job_size: number, detect_masks: boolean}} answers - the dialog.
 */
function sendFiles(s, files, skipped, { task_name: taskName, job_size: jobSize, detect_masks: detectMasks }) {
  const options = { onChange: s.progress.update, signal: s.signal, detectMasks, taskName: taskName ?? null, jobSize };
  follow(s, uploadFiles(s.project.id, files, options), skipped);
}

/**
 * Ask the name of the task and the images per job for files chosen or dropped by the person, then send them.
 * @param {Object} s - the state of the page.
 * @param {File[]} files - the files.
 * @param {number} [skipped=0] - files of a dropped folder that were left out because they are not images.
 */
export function startUpload(s, files, skipped = 0) {
  if (s.session !== null) {
    showToast(t("ui.data.busy"), { kind: "error" });
    return;
  }
  if (files.length === 0) {
    showToast(t("ui.data.no_images"), { kind: "error" });
    return;
  }
  addFilesDialog({
    projectId: s.project.id,
    tasks: s.tasks,
    count: files.length,
    masks: offersMasks(s.project) && mayHoldMasks(files),  // only a project with masks, and only when a file may be one
    onStart: (answers) => sendFiles(s, files, skipped, answers),
  });
}

/**
 * Give the hint of the empty Data page about the import of labelled images, for the annotation type of the project.
 * @param {Object} s - the state of the page.
 * @returns {string} the key: images with boxes, with polygons and masks, or sorted into one folder per class.
 */
export function labeledHint(s) {
  return BOX_TYPES.has(s.project.type) ? "ui.data.empty.labeled_boxes" : SHAPE_TYPES.has(s.project.type) ? "ui.data.empty.labeled_shapes" : "ui.data.empty.labeled";
}

/**
 * Show the boxes the import of the tracks of a video set: the classes it made and every number read again.
 * @param {Object} s - the state of the page.
 * @param {{classes_created: string[]}} result - the answer of the import.
 * @returns {Promise<void>} resolves when the page shows everything.
 */
async function finishTracks(s, result) {
  if (result.classes_created.length > 0) {
    await refreshClasses(s);
  }
  await Promise.allSettled([s.taskPanel.reload(), s.grid.reload(s.filter), s.referenceBar.reload(), readReview(s), readCounts(s), s.learn.refresh()]);
  paint(s);
}

/**
 * Follow the import job a dialog started.
 * @param {Object} s - the state of the page.
 * @param {Object} job - the queued job as the API gave it.
 */
function followJob(s, job) {
  follow(s, trackJob(job, { onChange: s.progress.update, signal: s.signal }));
}

/**
 * Start one of the ways to add images (the buttons and the phone menu both end here).
 * @param {Object} s - the state of the page.
 * @param {string} kind - "files", "folder", "video" or "labeled".
 */
export function startImport(s, kind) {
  const { project, tasks } = s;
  if (kind === "video") {
    videoDialog(project.id, tasks, (job) => followJob(s, job));
  } else if (kind === "folder") {
    folderDialog(project.id, tasks, (job) => followJob(s, job), offersMasks(project), () => startImport(s, "labeled"));
  } else if (kind === "labeled") {
    const onStarted = (job) => followJob(s, job);
    if (BOX_TYPES.has(project.type)) {
      openBoxesImport(project, onStarted, null, tasks, (result) => finishTracks(s, result));
    } else {
      (SHAPE_TYPES.has(project.type) ? openShapesImport : openLabeledImport)(project, onStarted, null, tasks);
    }
  } else {
    s.fileInput.click();
  }
}
