/**
 * An import in progress: starts or follows the `import_images` jobs, turns their answers into one progress
 * state for the card and one report for the page.
 *
 * A folder is one job. A selection of files is sent in batches (at most 200 files or 64 MB each, so one request
 * never gets too big; a photo and its mask always share a batch, because the server pairs them per request) and each batch is a job that must end before the next one is sent, because a project
 * accepts one import at a time. The progress and the report cover the whole selection.
 * @module components/import-session
 */

import { ApiError, api } from "../shell/api.js";
import { FINISHED_STATES, cancelJob, pollJob } from "../shell/poll.js";
import { postFiles } from "../shell/upload.js";
import { pathOf } from "./dropped-files.js";
import { groupUnits } from "./upload-units.js";

/** The kind of job this page follows. */
const IMPORT_KIND = "import_images";
/** Largest batch of an upload, in files and in bytes (a single bigger file goes alone). */
const BATCH_MAX_FILES = 200;
const BATCH_MAX_BYTES = 64 * 1024 * 1024;

/**
 * Split files into batches that fit the limits, in order. A photo and its masks (see `groupUnits`) are never split.
 * @param {File[]} files - the selection.
 * @param {number} [maxBytes] - most bytes in a batch (a file bigger than this still gets its own batch).
 * @param {number} [maxFiles] - most files in a batch.
 * @returns {File[][]} the batches; empty when there are no files. A unit bigger than the limits goes alone.
 */
function splitBatches(files, maxBytes = BATCH_MAX_BYTES, maxFiles = BATCH_MAX_FILES) {
  const batches = [];
  let batch = [];
  let bytes = 0;
  for (const unit of groupUnits(files.map(pathOf))) {
    const members = unit.map((position) => files[position]);
    const size = members.reduce((sum, file) => sum + file.size, 0);
    if (batch.length > 0 && (batch.length + members.length > maxFiles || bytes + size > maxBytes)) {
      batches.push(batch);
      batch = [];
      bytes = 0;
    }
    batch.push(...members);
    bytes += size;
  }
  if (batch.length > 0) {
    batches.push(batch);
  }
  return batches;
}

/**
 * Add up a few counts.
 * @param {Object[]} list - objects with `added`, `duplicates`, `restored`, `refused`, `ignored`, `unreadable`,
 *   `total`, `masks`, `masks_unsure` and `similar` (frames of a video skipped as nearly equal).
 * @returns {{added: number, duplicates: number, restored: number, refused: number, ignored: number,
 *   unreadable: number, total: number, masks: number, masks_unsure: number, similar: number}} the sums.
 */
function sumCounts(list) {
  const sum = { added: 0, duplicates: 0, restored: 0, refused: 0, ignored: 0, unreadable: 0, total: 0, masks: 0, masks_unsure: 0, similar: 0 };
  for (const counts of list) {
    for (const key of Object.keys(sum)) {
      sum[key] += counts[key] ?? 0;
    }
  }
  return sum;
}

/**
 * Turn a finished (or any) job into the report the page shows.
 * @param {Object} job - the job as the API gave it.
 * @returns {Object} `{jobId, state, errorCode, errorParams, counts, known, refused, refusedOmitted, duplicates, duplicatesOmitted, ignored, ignoredOmitted, unreadable, unreadableOmitted, dataFolders, labels, task, source,
 *   path, started, finished}`; `task` is the task that got the images (`{id, name, images, open}`, null when none was added); `known` is false when the job has no result (it failed before its end), so the counts are not real
 *   zeros; `labels` is the labelling report of an import with classes or boxes, else null; `format` is the
 *   format of an import with boxes (`coco`, `yolo` or `cvat`), else null.
 */
function reportFromJob(job) {
  const result = job.result ?? {};
  return {
    jobId: job.id,
    state: job.state,
    errorCode: job.error_code ?? null,
    errorParams: job.error_params ?? {},
    counts: sumCounts([{ ...(result.counts ?? {}), similar: result.video?.skipped ?? 0 }]),  // a video says how many frames it skipped
    known: job.result !== null && job.result !== undefined,  // a job that failed before its end has no counts
    refused: result.refused ?? [],
    refusedOmitted: result.refused_omitted ?? 0,
    duplicates: result.duplicates ?? [],
    duplicatesOmitted: result.duplicates_omitted ?? 0,
    ignored: result.ignored ?? [],
    ignoredOmitted: result.ignored_omitted ?? 0,
    unreadable: result.unreadable ?? [],
    unreadableOmitted: result.unreadable_omitted ?? 0,
    dataFolders: result.data_folders ?? [],
    labels: result.labels ?? null,
    task: result.task ?? null,
    source: job.params?.source ?? "folder",
    format: job.params?.format ?? null,
    path: job.params?.path ?? null,
    started: job.started ?? null,
    finished: job.finished ?? null,
  };
}

/**
 * Join the reports of the batches of an upload into one.
 * @param {Object[]} reports - the reports in order (see `reportFromJob`).
 * @param {boolean} cancelled - true when the person cancelled (also between two batches).
 * @returns {Object} one report; its state is the first batch that did not end `done`, else `cancelled` when asked
 *   to, else `done`.
 */
function mergeReports(reports, cancelled) {
  const bad = reports.find((report) => report.state !== "done");
  const state = bad ? bad.state : cancelled ? "cancelled" : "done";
  return {
    jobId: reports.at(-1)?.jobId ?? null,
    state,
    errorCode: bad?.errorCode ?? null,
    errorParams: bad?.errorParams ?? {},
    counts: sumCounts(reports.map((report) => report.counts)),
    known: reports.length === 0 || reports.some((report) => report.known),
    refused: reports.flatMap((report) => report.refused),
    refusedOmitted: reports.reduce((total, report) => total + report.refusedOmitted, 0),
    duplicates: reports.flatMap((report) => report.duplicates),
    duplicatesOmitted: reports.reduce((total, report) => total + report.duplicatesOmitted, 0),
    ignored: reports.flatMap((report) => report.ignored),
    ignoredOmitted: reports.reduce((total, report) => total + report.ignoredOmitted, 0),
    unreadable: reports.flatMap((report) => report.unreadable),
    unreadableOmitted: reports.reduce((total, report) => total + report.unreadableOmitted, 0),
    dataFolders: reports.flatMap((report) => report.dataFolders),
    labels: null,
    task: reports.map((report) => report.task).filter(Boolean).at(-1) ?? null,  // its `images` is the running total
    source: "upload",
    path: null,
    started: reports[0]?.started ?? null,
    finished: reports.at(-1)?.finished ?? null,
  };
}

/**
 * Build the report of an import that could not even start.
 * @param {ApiError} error - what the API said.
 * @returns {Object} a `failed` report with no counts.
 */
function failedReport(error) {
  return {
    ...mergeReports([], false),
    known: false,
    state: "failed",
    errorCode: error.code,
    errorParams: error.params ?? {},
    errorText: error.message,
  };
}

/**
 * Describe a job as the state of the progress card.
 * @param {Object} job - the job.
 * @returns {Object} `{stage, done, total, eta}` where stage is "queued", "scanning" (total not known yet),
 *   "frames" (the frames of a video being read), "importing" (the images) or "labeling" (the classes set on them
 *   after the images).
 */
function stateFromJob(job) {
  const total = job.progress.total;
  let stage = "importing";
  if (job.state === "queued") {
    stage = "queued";
  } else if (total === 0) {
    stage = "scanning";
  } else if (job.progress.unit === "labels") {
    stage = "labeling";
  } else if (job.progress.phase === "frames") {
    stage = "frames";
  }
  return { stage, done: job.progress.done, total, eta: job.eta_seconds };
}

/**
 * Give the progress card the state of a job followed by `trackJob`.
 * @param {Object} s - the state of the tracking: `{detail, onChange, cancelling, last}`.
 * @param {Object} current - the job as the API gave it.
 */
function emitTracked(s, current) {
  s.onChange({ ...s.detail, ...stateFromJob(current), cancelling: s.cancelling });
}

/**
 * Ask the job followed by `trackJob` to stop, showing "cancelling" meanwhile.
 * @param {Object} s - the state of the tracking.
 * @returns {Promise<void>} resolves when the request was answered.
 */
async function cancelTracked(s) {
  s.cancelling = true;
  emitTracked(s, s.last);
  if (!FINISHED_STATES.includes(s.last.state)) {
    await cancelJob(s.last.id);
  }
}

/**
 * Follow a job that is already queued or running (a folder, or one found again after a reload).
 * @param {Object} job - the job as the API gave it.
 * @param {Object} hooks - `onChange(state)` is called with the progress state; `signal` stops the following.
 * @returns {{finished: Promise<Object|null>, cancel: Function}} `finished` resolves with the report (null when
 *   the signal stopped it); `cancel()` asks the job to stop (the images done so far are kept).
 */
export function trackJob(job, { onChange, signal }) {
  const detail = { source: job.params?.source ?? "folder", format: job.params?.format ?? null, path: job.params?.path ?? null, files: job.params?.files ?? 0 };
  const s = { detail, onChange, cancelling: false, last: job };
  emitTracked(s, job);
  const finished = (async () => {
    const ended = await pollJob(
      job.id,
      (current) => {
        s.last = current;
        emitTracked(s, current);
      },
      signal,
    );
    return ended ? reportFromJob(ended) : null;
  })();
  return { finished, cancel: () => cancelTracked(s) };
}

/**
 * Say how a batch of an upload joins its task: the first batch makes the task (with its name and job size) and
 * leaves it open when more batches follow, the next ones add to it with its id, and the last one closes it.
 * @param {Object} options - the batch.
 * @param {number|null} options.taskId - the id of the task the earlier batches made (null before the first).
 * @param {boolean} options.last - true for the last batch.
 * @param {string|null} options.taskName - the name of the new task.
 * @param {number|null} options.jobSize - images per job of the new task.
 * @returns {Object} the form fields: `task_name`, `job_size`, `task` and `open`; the ones that do not apply are null.
 */
export function batchFields({ taskId, last, taskName, jobSize }) {
  return {
    task: taskId,
    task_name: taskId === null ? taskName : null,
    job_size: taskId === null ? jobSize : null,
    open: last ? null : true,
  };
}

/**
 * Close a task that an upload left open (cancelled or failed between two batches), so it is not cut off later.
 * @param {string} projectId - the project id.
 * @param {number} taskId - the task id.
 * @returns {Promise<void>} resolves when the request was answered (a refusal is ignored: the app closes it itself).
 */
async function closeTask(projectId, taskId) {
  try {
    await api(`/api/projects/${projectId}/tasks/${taskId}`, { method: "PATCH", body: { open: false }, quiet: true });
  } catch (error) {
    /* the app closes an open task that got no batch for 30 minutes */
  }
}

/**
 * Give the progress card the state of an upload.
 * @param {Object} s - the state of the upload: `{detail, onChange, cancelling, last, ...}`.
 * @param {Object} state - what changed in the progress state.
 */
function emitUpload(s, state) {
  s.last = { ...s.detail, ...state };
  s.onChange({ ...s.last, cancelling: s.cancelling });
}

/**
 * Send the batches one after the other, each one followed until its job ends.
 * @param {Object} s - the state of the upload (see `uploadFiles`): `{projectId, signal, sender, total, runningJob, ...}`.
 * @param {File[][]} batches - the batches in order.
 * @param {Object} fields - `{detectMasks, taskName, jobSize}`.
 * @returns {Promise<Object|null>} the report of all the batches (null when the signal stopped it).
 */
async function sendBatches(s, batches, { detectMasks, taskName, jobSize }) {
  const { projectId, total } = s;
  const reports = [];
  let taskId = null;
  let doneFiles = 0;
  let sentBytes = 0;
  for (const [index, batch] of batches.entries()) {
    if (s.cancelling) {
      break;
    }
    const batchBytes = batch.reduce((sum, file) => sum + file.size, 0);
    const batchNumber = index + 1;
    emitUpload(s, { stage: "sending", done: doneFiles, total, eta: null, bytesSent: sentBytes, batch: batchNumber });
    let job;
    try {
      job = await postFiles(`/api/projects/${projectId}/images/upload`, batch, {
        signal: s.sender.signal,
        paths: batch.map(pathOf),
        fields: { detect_masks: detectMasks, ...batchFields({ taskId, last: index === batches.length - 1, taskName, jobSize }) },
        onProgress: (loaded, size) =>
          emitUpload(s, {
            stage: "sending",
            done: doneFiles,
            total,
            eta: null,
            bytesSent: sentBytes + batchBytes * (loaded / (size || 1)),
            batch: batchNumber,
          }),
      });
    } catch (error) {
      if (error.code !== "aborted") {
        reports.push(failedReport(error));
      }
      break;
    }
    s.runningJob = job.id;
    const ended = await pollJob(
      job.id,
      (current) => {
        const state = stateFromJob(current);
        emitUpload(s, { ...state, done: doneFiles + state.done, total, bytesSent: sentBytes + batchBytes, batch: batchNumber });
      },
      s.signal,
    );
    s.runningJob = null;
    if (!ended) {
      return null;
    }
    reports.push(reportFromJob(ended));
    taskId = reports.at(-1).task?.id ?? taskId;
    doneFiles += batch.length;
    sentBytes += batchBytes;
    if (ended.state !== "done") {
      break;
    }
  }
  const merged = mergeReports(reports, s.cancelling);
  if (taskId !== null && merged.state !== "done") {
    await closeTask(projectId, taskId);  // stopped between two batches: the task keeps what arrived
  }
  const failed = reports.find((report) => report.errorText);
  return failed ? { ...merged, errorText: failed.errorText } : merged;
}

/**
 * Stop sending and cancel the batch that is running.
 * @param {Object} s - the state of the upload.
 * @returns {Promise<void>} resolves when the request was answered.
 */
async function cancelUpload(s) {
  s.cancelling = true;
  s.onChange({ ...s.last, cancelling: true });
  s.sender.abort();
  if (s.runningJob) {
    await cancelJob(s.runningJob);
  }
}

/**
 * Send files to a project in batches and import them.
 * @param {string} projectId - the project id.
 * @param {File[]} files - the files.
 * @param {Object} hooks - `onChange(state)` gets the progress state; `signal` stops everything when the page goes.
 * @param {boolean} [hooks.detectMasks] - keep segmentation masks with their photos (sent with every batch).
 * @param {string|null} [hooks.taskName] - the name of the new task (null: the server's default, `Task <n>`).
 * @param {number|null} [hooks.jobSize] - images per job of the new task (null: one job with every image).
 * @returns {{finished: Promise<Object|null>, cancel: Function}} `finished` resolves with one report for all the
 *   batches (null when the signal stopped it); `cancel()` stops sending and cancels the running batch.
 */
export function uploadFiles(projectId, files, { onChange, signal, detectMasks = true, taskName = null, jobSize = null }) {
  const batches = splitBatches(files);
  const total = files.length;
  const bytesTotal = files.reduce((sum, file) => sum + file.size, 0);
  const detail = { source: "upload", files: total, bytesTotal, path: null, batchCount: batches.length };
  const s = {
    projectId, onChange, signal, total, detail,
    sender: new AbortController(),
    cancelling: false,
    runningJob: null,
    last: { ...detail, stage: "sending", done: 0, total, eta: null, bytesSent: 0, batch: 1 },
  };
  const finished = sendBatches(s, batches, { detectMasks, taskName, jobSize });
  return { finished, cancel: () => cancelUpload(s) };
}

/**
 * Find the import of a project that should be on screen: one still running, else the latest one that ended.
 * @param {Object[]} jobs - the jobs of the project, newest first (see `projectJobs`).
 * @returns {{running: Object|null, last: Object|null, finished: Object[]}} the running job (else the oldest queued
 *   one), the newest finished one and every finished one, as the API gives them.
 */
export function findImports(jobs) {
  const imports = jobs.filter((job) => job.kind === IMPORT_KIND);
  const active = imports.filter((job) => !FINISHED_STATES.includes(job.state));
  return {
    // the one that is running, not a queued one that is only waiting for it (the list is newest first)
    running: active.find((job) => job.state === "running") ?? active.at(-1) ?? null,
    last: imports.find((job) => FINISHED_STATES.includes(job.state)) ?? null,
    finished: imports.filter((job) => FINISHED_STATES.includes(job.state)),
  };
}

/**
 * Give the jobs the report of the last import adds up: an upload sent in batches is several jobs that fill
 * one task, so its report adds up every finished job of that task (the last job alone would count only its
 * batch).
 * @param {Object} last - the newest finished import job.
 * @param {Object[]} finished - every finished import job, newest first.
 * @returns {Object[]} the jobs, newest first: `last` alone unless it is a batch of such an upload.
 */
function lastImportJobs(last, finished) {
  const task = last.result?.task;
  if (!task || last.params?.source !== "upload") {
    return [last];
  }
  const batches = finished.filter((job) => job.params?.source === "upload" && job.result?.task?.id === task.id);
  return batches.length < 2 ? [last] : batches;
}

/**
 * Build the report of the last import after a reload (see `lastImportJobs`).
 * @param {Object} last - the newest finished import job.
 * @param {Object[]} finished - every finished import job, newest first.
 * @returns {Object} the report (see `reportFromJob`).
 */
export function reportOfLast(last, finished) {
  const jobs = lastImportJobs(last, finished);
  if (jobs.length < 2) {
    return reportFromJob(last);
  }
  const merged = mergeReports([...jobs].reverse().map(reportFromJob), false);
  return { ...merged, jobId: last.id };
}

/**
 * Read the report of the last import after a reload. The job list leaves out the files an import names, so
 * the jobs of the report are read whole first (when that fails, the report has the counts only).
 * @param {Object} last - the newest finished import job, as the job list gives it.
 * @param {Object[]} finished - every finished import job, newest first, as the job list gives them.
 * @returns {Promise<Object>} the report (see `reportOfLast`).
 */
export async function readReportOfLast(last, finished) {
  try {
    const paths = lastImportJobs(last, finished).map((job) => `/api/jobs/${encodeURIComponent(job.id)}`);
    const whole = await Promise.all(paths.map((path) => api(path, { quiet: true })));
    return reportOfLast(whole[0], whole);
  } catch (error) {
    return reportOfLast(last, finished);  // the counts without the names of the files
  }
}
