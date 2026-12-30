/**
 * Follow a job of the queue: ask `GET /api/jobs/{id}` until it ends, every half second at first and then more slowly.
 *
 * The loop is one timer at a time (a slow answer never piles requests up) and stops as soon as the signal is
 * aborted, which the pages do when the person leaves them. A failed request (the server is busy, or the
 * network blinked) is retried more slowly; only "this job does not exist" ends the loop with an error.
 * `cancelJob` asks the queue to stop one, `resumeJob` to go on with one that was cancelled or interrupted. `projectJobs` reads the jobs of a project. `findActiveJob` finds a job that
 * is still waiting or running, to follow it again after a reload or a visit to another screen, and `findPausedJob` the
 * paused one a screen offers to resume.
 * @module shell/poll
 */

import { ApiError, api } from "./api.js";

/** States after which a job never changes again. */
export const FINISHED_STATES = ["done", "failed", "cancelled"];

const FAST_MS = 500;
const MEDIUM_MS = 1000;
const SLOW_MS = 2000;
const FAST_ANSWERS = 6;  // answers read at the fast pace: the first three seconds
const MEDIUM_ANSWERS = 30;  // then answers read every second: the first half minute
const PROJECT_ENDED = 50;  // the ended jobs of a project read: an upload of 10,000 files sent in 50 batches reports whole

/** The poller of each job followed now, by job id: a page asks the server once per answer, however many listen. */
const followed = new Map();
const reporting = new Set();
/** The read of the job list of each project, by project id: waiting for its answer, or answered a moment ago. */
const listing = new Map();
const LISTING_KEPT_MS = 1500;  // how long an answered read is shared: the parts of a page opening together

/**
 * Wait, unless the signal is aborted first.
 * @param {number} ms - how long.
 * @param {AbortSignal} signal - stops the wait.
 * @returns {Promise<void>} resolves after `ms`, or at once when aborted.
 */
export function pause(ms, signal) {
  return new Promise((resolve) => {
    const timer = window.setTimeout(resolve, ms);
    signal.addEventListener(
      "abort",
      () => {
        window.clearTimeout(timer);
        resolve();
      },
      { once: true },
    );
  });
}

/**
 * Give how long to wait after the n-th answer: half a second while a job is new (a short one ends quickly), a second
 * for the first half minute and two seconds after that (a long learning needs no finer reading).
 * @param {number} answers - the answers received so far.
 * @returns {number} the wait in milliseconds.
 */
function paceAfter(answers) {
  if (answers <= FAST_ANSWERS) {
    return FAST_MS;
  }
  return answers <= FAST_ANSWERS + MEDIUM_ANSWERS ? MEDIUM_MS : SLOW_MS;
}

/**
 * Tell every listener of a followed job about an answer.
 * @param {{listeners: Set<Function>, last: Object|null}} shared - the poller of the job.
 * @param {Object} job - the job as the API gave it.
 */
function broadcast(shared, job) {
  shared.last = job;
  for (const listener of [...shared.listeners]) {
    listener(job);
  }
}

/**
 * Ask the job until it ends or the poller is aborted.
 * @param {string} jobId - the job id.
 * @param {{listeners: Set<Function>, last: Object|null, controller: AbortController}} shared - the poller of the job.
 * @returns {Promise<Object|null>} the finished job, or null when the poller was stopped first.
 * @throws {ApiError} when the job does not exist (any more).
 */
async function loopJob(jobId, shared) {
  const { signal } = shared.controller;
  let delay = FAST_MS;
  let answers = 0;
  try {
    while (!signal.aborted) {
      try {
        const job = await api(`/api/jobs/${jobId}`, { quiet: true });
        if (signal.aborted) {
          return null;
        }
        answers += 1;
        delay = paceAfter(answers);
        broadcast(shared, job);
        if (FINISHED_STATES.includes(job.state)) {
          return job;
        }
      } catch (error) {
        if (error instanceof ApiError && error.status === 404) {
          throw error;
        }
        delay = SLOW_MS;
      }
      await pause(delay, signal);
    }
    return null;
  } finally {
    if (followed.get(jobId) === shared) {
      followed.delete(jobId);
    }
  }
}

/**
 * Stop listening to a followed job; the poller stops when nobody is left.
 * @param {{listeners: Set<Function>, controller: AbortController}} shared - the poller of the job.
 * @param {string} jobId - the job id.
 * @param {Function} listener - the listener to remove.
 */
function leave(shared, jobId, listener) {
  shared.listeners.delete(listener);
  if (shared.listeners.size === 0) {
    if (followed.get(jobId) === shared) {
      followed.delete(jobId);
    }
    shared.controller.abort();
  }
}

/**
 * Follow a job until it finishes. A page has one poller per job: a second call for a job already followed listens
 * to the same answers (it is told the last one at once) instead of asking again.
 * @param {string} jobId - the job id.
 * @param {Function} onUpdate - called with the job (as the API gives it) after every answer.
 * @param {AbortSignal} signal - aborting it stops this listener, and the polling when it was the last one.
 * @returns {Promise<Object|null>} the finished job, or null when the signal stopped the loop first.
 * @throws {ApiError} when the job does not exist (any more).
 */
export function pollJob(jobId, onUpdate, signal) {
  if (signal.aborted) {
    return Promise.resolve(null);
  }
  let shared = followed.get(jobId);
  if (!shared) {
    shared = { listeners: new Set(), last: null, controller: new AbortController(), done: null };
    followed.set(jobId, shared);
    shared.done = loopJob(jobId, shared);
  }
  shared.listeners.add(onUpdate);
  if (shared.last !== null) {
    onUpdate(shared.last);
  }
  const stopped = new Promise((resolve) => {
    signal.addEventListener("abort", () => {
      leave(shared, jobId, onUpdate);
      resolve(null);
    }, { once: true });
  });
  return Promise.race([shared.done, stopped]);
}

/**
 * Ask the queue to cancel a job. A job that already ended is no error: the poll shows how it ended.
 * @param {string} jobId - the job id.
 * @returns {Promise<Object|null>} the job as the API gives it after the request (a running one has
 *   `cancel_requested` set, so screens draw "Cancelling" from it), or null when it had already ended.
 * @throws {ApiError} when the request failed for another reason.
 */
export async function cancelJob(jobId) {
  try {
    return await api(`/api/jobs/${encodeURIComponent(jobId)}/cancel`, { method: "POST", quiet: true });
  } catch (error) {
    if (!(error instanceof ApiError) || error.status !== 409) {
      throw error;
    }
    return null;
  }
}

/**
 * Ask the queue to put a cancelled or interrupted job back in the queue, to go on from where it stopped. A refusal
 * (it can no longer resume, or the same work already waits or runs) shows as a toast.
 * @param {string} jobId - the job.
 * @returns {Promise<Object>} the job, waiting again.
 */
export function resumeJob(jobId) {
  return api(`/api/jobs/${encodeURIComponent(jobId)}/resume`, { method: "POST" });
}

/**
 * Ask a running fine-tuning of classes to stop now and make a version from its best epoch so far. A job that already
 * ended is no error: the poll shows how it ended.
 * @param {string} jobId - the job id.
 * @returns {Promise<Object|null>} the job as the API gives it, or null when it had already ended.
 * @throws {ApiError} when the request failed for another reason.
 */
export async function keepBestEpoch(jobId) {
  try {
    return await api(`/api/jobs/${encodeURIComponent(jobId)}/keep-best`, { method: "POST", quiet: true });
  } catch (error) {
    if (!(error instanceof ApiError) || error.status !== 409) {
      throw error;
    }
    return null;
  }
}

/**
 * Cancel the job a section follows: its Cancel button turns off and a failed request is ignored (the poll shows
 * how the job ended).
 * @param {{jobId: string|null, cancel: HTMLElement}} s - the section (`jobId` is the job followed, `cancel` its button).
 * @returns {Promise<void>} resolves when the request was answered.
 */
export async function cancelFollowedJob(s) {
  if (!s.jobId) {
    return;
  }
  s.cancel.disabled = true;
  await cancelJob(s.jobId).catch(() => null);
}

/**
 * Stop sharing a read of the job list of a project (a newer read stays).
 * @param {string} projectId - the project.
 * @param {Promise<Object[]>} read - the read to forget.
 */
function forgetListing(projectId, read) {
  if (listing.get(projectId) === read) {
    listing.delete(projectId);
  }
}

/**
 * Read the jobs of a project: those queued or running, then the last ones that ended (at most `PROJECT_ENDED`), newest
 * first. The parts of a page that open together (the import, the export, the Learn button and the versions) share one
 * read, while it waits for its answer and for a moment after it, so a page asks the server once as it opens (the
 * readings that follow the queue come seconds apart, so they ask again).
 * @param {string} projectId - the project.
 * @param {boolean} [fresh] - true to ask again now: a reading made because the queue changed must not get an answer
 *   from before the change.
 * @returns {Promise<Object[]>} the jobs as the API gives them; do not change the list, other readers share it.
 */
export function projectJobs(projectId, fresh = false) {
  let read = listing.get(projectId);
  if (read === undefined || fresh) {
    const project = `/api/jobs?project=${encodeURIComponent(projectId)}`;
    read = Promise.all([
      api(`${project}&state=queued&state=running`, { quiet: true }),
      api(`${project}&state=done&state=failed&state=cancelled&limit=${PROJECT_ENDED}`, { quiet: true }),
    ]).then(([live, ended]) => [...live.jobs, ...ended.jobs]);
    listing.set(projectId, read);
    read.then(() => window.setTimeout(forgetListing, LISTING_KEPT_MS, projectId, read), () => forgetListing(projectId, read));
  }
  return read;
}

/**
 * Find a job of a project that has not ended yet (queued or running), the newest one that matches.
 * @param {string} projectId - the project.
 * @param {Function} matches - called with a job; true to take it.
 * @param {Promise<Object[]>|null} [jobs] - the job list the page already asks for (see `projectJobs`); null reads it.
 * @returns {Promise<Object|null>} the job as the API gives it, or null when there is none (or the list could not be
 *   read: the caller then simply does not reattach).
 */
export async function findActiveJob(projectId, matches, jobs = null) {
  try {
    const listed = await (jobs ?? projectJobs(projectId));
    return listed.find((job) => !FINISHED_STATES.includes(job.state) && matches(job)) ?? null;
  } catch (error) {
    return null;
  }
}

/**
 * Find the paused job of a work: the newest ended job that matches, when it can go on from where it stopped (paused,
 * or interrupted when the app closed: the `resumable` of the queue, the one rule every screen and the CLI follow). A
 * work that ended after it (done, failed or started over) leaves nothing to resume.
 * @param {string} projectId - the project.
 * @param {Function} matches - called with a job; true for a job of the work.
 * @param {Promise<Object[]>|null} [jobs] - the job list the page already asks for (see `projectJobs`); null reads it.
 * @returns {Promise<Object|null>} the paused job as the API gives it, or null (also when the list could not be read).
 */
export async function findPausedJob(projectId, matches, jobs = null) {
  try {
    const listed = await (jobs ?? projectJobs(projectId));
    const last = listed.find((job) => FINISHED_STATES.includes(job.state) && matches(job)) ?? null;
    return last?.resumable === true ? last : null;
  } catch (error) {
    return null;
  }
}

/**
 * Run the report of a job (the messages that say how it ends) unless one is already running for it: a page made
 * again while the job runs (another tab and back) does not say everything twice.
 * @param {string} jobId - the job id.
 * @param {Function} report - starts the report; it gives a promise that resolves when the report ends.
 * @returns {Promise<*>} what the report gave, or undefined when one was already running.
 */
export async function reportOnce(jobId, report) {
  if (reporting.has(jobId)) {
    return undefined;
  }
  reporting.add(jobId);
  try {
    return await report();
  } finally {
    reporting.delete(jobId);
  }
}
