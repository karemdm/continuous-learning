/**
 * Follow a job of the queue: ask `GET /api/jobs/{id}` every half second until it ends.
 *
 * The loop is one timer at a time (a slow answer never piles requests up) and stops as soon as the signal is
 * aborted, which the pages do when the person leaves them. A failed request (the server is busy, or the
 * network blinked) is retried more slowly; only "this job does not exist" ends the loop with an error.
 * `findActiveJob` finds a job that is still waiting or running, to follow it again after a reload or a visit to
 * another screen.
 * @module shell/poll
 */

import { ApiError, api } from "./api.js";

/** States after which a job never changes again. */
export const FINISHED_STATES = ["done", "failed", "cancelled"];

const FAST_MS = 500;
const SLOW_MS = 2000;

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
 * Poll a job until it finishes.
 * @param {string} jobId - the job id.
 * @param {Function} onUpdate - called with the job (as the API gives it) after every answer.
 * @param {AbortSignal} signal - aborting it stops the loop.
 * @returns {Promise<Object|null>} the finished job, or null when the signal stopped the loop first.
 * @throws {ApiError} when the job does not exist (any more).
 */
export async function pollJob(jobId, onUpdate, signal) {
  let delay = FAST_MS;
  while (!signal.aborted) {
    try {
      const job = await api(`/api/jobs/${jobId}`, { quiet: true });
      if (signal.aborted) {
        return null;
      }
      delay = FAST_MS;
      onUpdate(job);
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
}

/**
 * Find a job of a project that has not ended yet (queued or running), the newest one that matches.
 * @param {string} projectId - the project.
 * @param {Function} matches - called with a job; true to take it.
 * @returns {Promise<Object|null>} the job as the API gives it, or null when there is none (or the list could not be
 *   read: the caller then simply does not reattach).
 */
export async function findActiveJob(projectId, matches) {
  try {
    const { jobs } = await api(`/api/jobs?project=${encodeURIComponent(projectId)}`, { quiet: true });
    return jobs.find((job) => !FINISHED_STATES.includes(job.state) && matches(job)) ?? null;
  } catch (error) {
    return null;
  }
}
