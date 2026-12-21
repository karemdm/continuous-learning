/**
 * The project archive on the Projects page: "Import a project" in the header, "Export project" in the menu of a
 * project, and the card that follows the job. On arrival the page takes back an archive job that still runs, or
 * the last one that ended if it was never shown: the end of a job is said once. When an import ends the list is read
 * again and the new project is highlighted; the card of an import goes away once its project is no longer listed.
 * @module components/archive-panel
 */

import { FINISHED_STATES, cancelJob, pollJob } from "../shell/poll.js";
import { projectHref } from "../shell/routes.js";
import { readSetting, writeSetting } from "../shell/store.js";
import { ARCHIVE_FOLDER_KEY, openArchiveExportDialog, openArchiveImportDialog } from "./archive-dialogs.js";
import { createArchiveCard, findArchiveJob } from "./archive-card.js";

/** The id of the last archive job whose end was shown (or hidden), so it does not come back on the next visit. */
const DISMISSED_KEY = "archive_dismissed";

/**
 * Draw a job in the card (null empties it); the end of a job is said once, so it is remembered as shown.
 * @param {Object} s - the state of the panel.
 * @param {Object|null} job - the job, or null.
 */
function show(s, job) {
  s.shown = job;
  s.card.update(job);
  if (job !== null && FINISHED_STATES.includes(job.state)) {
    writeSetting(DISMISSED_KEY, job.id);
  }
}

/**
 * Follow a job until it ends, then read the list again after an import.
 * @param {Object} s - the state of the panel.
 * @param {Object} job - the job as the API gave it.
 * @returns {Promise<void>} resolves when the job ended or the page was left.
 */
async function follow(s, job) {
  s.controller?.abort();
  s.controller = new AbortController();
  show(s, job);
  const onUpdate = (current) => (s.root.isConnected ? show(s, current) : s.controller.abort());
  try {
    const ended = await pollJob(job.id, onUpdate, s.controller.signal);
    if (ended?.state === "done" && ended.kind === "import_project" && ended.result?.project) {
      await s.refresh(ended.result.project);
    }
  } catch (error) {
    show(s, null);  // the job is gone (the app restarted): nothing to follow
  }
}

/**
 * Show the page of a project.
 * @param {string} projectId - the project id.
 */
function openProject(projectId) {
  window.location.hash = projectHref(projectId);
}

/**
 * Hide the card and remember the job, so it is not shown again.
 * @param {Object} s - the state of the panel.
 * @param {string} jobId - the job.
 */
function dismiss(s, jobId) {
  writeSetting(DISMISSED_KEY, jobId);
  show(s, null);
}

/**
 * Ask the job to stop and say so in the card.
 * @param {Object} s - the state of the panel.
 * @param {string} jobId - the job.
 */
function cancel(s, jobId) {
  cancelJob(jobId).then((job) => job && show(s, job), () => undefined);
}

/**
 * Take back the job of an earlier visit: one that still runs, or the last that ended unless it was hidden.
 * @param {Object} s - the state of the panel.
 * @returns {Promise<void>} resolves when the card shows it (or nothing).
 */
async function adopt(s) {
  const job = await findArchiveJob();
  if (job === null || !s.root.isConnected) {
    return;
  }
  if (!FINISHED_STATES.includes(job.state)) {
    await follow(s, job);
  } else if (readSetting(DISMISSED_KEY, "") !== job.id) {
    show(s, job);
    keepProjects(s, s.listed);  // the list may have been read before the job
  }
}

/**
 * Empty the card of an ended import whose project is no longer listed (deleted since): Open project would lead to
 * "Project not found".
 * @param {Object} s - the state of the panel.
 * @param {Array<string>|null} ids - the ids of the projects listed now (null before the list is read).
 */
function keepProjects(s, ids) {
  s.listed = ids;
  const job = s.shown;
  const project = job?.kind === "import_project" && FINISHED_STATES.includes(job.state) ? job.result?.project : null;
  if (project && ids !== null && !ids.includes(project)) {
    show(s, null);
  }
}

/**
 * Put the archive on the Projects page.
 * @param {HTMLElement} root - the page.
 * @param {Function} refresh - reads the list again; takes the id of the project to highlight.
 * @returns {{exportProject: Function, keepProjects: Function}} `exportProject(project)` opens the export dialog of a
 *   project; `keepProjects(ids)` is called with the ids of the projects each time the list is read.
 */
export function mountArchive(root, refresh) {
  const s = { root, refresh, controller: null, card: null, shown: null, listed: null };
  s.card = createArchiveCard({
    onCancel: (jobId) => cancel(s, jobId),
    onDismiss: (jobId) => dismiss(s, jobId),
    onOpen: openProject,
    folder: () => readSetting(ARCHIVE_FOLDER_KEY, ""),
  });
  root.querySelector("#archive-slot").replaceChildren(s.card.element);
  root.querySelector("#import-archive").addEventListener("click", () => openArchiveImportDialog((job) => follow(s, job)));
  adopt(s);
  return {
    exportProject: (project) => openArchiveExportDialog(project, (job) => follow(s, job)),
    keepProjects: (ids) => keepProjects(s, ids),
  };
}
