/**
 * The project archive on the Projects page: "Import a project" in the header, "Export project" in the menu of a
 * project, and the card that follows the job. On arrival the page takes back an archive job that still runs, or
 * the last one that ended until it is hidden. When an import ends the list is read again and the new project is
 * highlighted.
 * @module components/archive-panel
 */

import { FINISHED_STATES, pollJob } from "../shell/poll.js";
import { projectHref } from "../shell/routes.js";
import { readSetting, writeSetting } from "../shell/store.js";
import { ARCHIVE_FOLDER_KEY, openArchiveExportDialog, openArchiveImportDialog } from "./archive-dialogs.js";
import { cancelArchive, createArchiveCard, findArchiveJob } from "./archive-card.js";

/** The id of the last archive job the person hid, so it does not come back on the next visit. */
const DISMISSED_KEY = "archive_dismissed";

/**
 * Follow a job until it ends, then read the list again after an import.
 * @param {Object} s - the state of the panel.
 * @param {Object} job - the job as the API gave it.
 * @returns {Promise<void>} resolves when the job ended or the page was left.
 */
async function follow(s, job) {
  s.controller?.abort();
  s.controller = new AbortController();
  s.card.update(job);
  const onUpdate = (current) => (s.root.isConnected ? s.card.update(current) : s.controller.abort());
  try {
    const ended = await pollJob(job.id, onUpdate, s.controller.signal);
    if (ended?.state === "done" && ended.kind === "import_project" && ended.result?.project) {
      await s.refresh(ended.result.project);
    }
  } catch (error) {
    s.card.update(null);  // the job is gone (the app restarted): nothing to follow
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
  s.card.update(null);
}

/**
 * Ask the job to stop and say so in the card.
 * @param {Object} s - the state of the panel.
 * @param {string} jobId - the job.
 */
function cancel(s, jobId) {
  s.card.markCancelling();
  cancelArchive(jobId).catch(() => undefined);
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
    s.card.update(job);
  }
}

/**
 * Put the archive on the Projects page.
 * @param {HTMLElement} root - the page.
 * @param {Function} refresh - reads the list again; takes the id of the project to highlight.
 * @returns {{exportProject: Function}} `exportProject(project)` opens the export dialog of a project.
 */
export function mountArchive(root, refresh) {
  const s = { root, refresh, controller: null, card: null };
  s.card = createArchiveCard({
    onCancel: (jobId) => cancel(s, jobId),
    onDismiss: (jobId) => dismiss(s, jobId),
    onOpen: openProject,
    folder: () => readSetting(ARCHIVE_FOLDER_KEY, ""),
  });
  root.querySelector("#archive-slot").replaceChildren(s.card.element);
  root.querySelector("#import-archive").addEventListener("click", () => openArchiveImportDialog((job) => follow(s, job)));
  adopt(s);
  return { exportProject: (project) => openArchiveExportDialog(project, (job) => follow(s, job)) };
}
