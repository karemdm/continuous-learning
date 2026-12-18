/**
 * Waiting for a job of the queue to end, shared by the parts of Curation that start one (health, map, install).
 * @module components/curation/curation-jobs
 */

import { api } from "../../shell/api.js";

const POLL_MS = 500;
const POLL_TRIES = 1200;  // ten minutes

/**
 * Wait until a job ends, polling its state.
 * @param {string} jobId - the job.
 * @param {Function} [onPoll] - called with the job at each poll while it is queued or runs (for its progress).
 * @returns {Promise<Object|null>} the finished job, or null when it did not end in the time allowed.
 */
export async function waitForJob(jobId, onPoll = null) {
  for (let tries = 0; tries < POLL_TRIES; tries += 1) {
    const job = await api(`/api/jobs/${jobId}`, { quiet: true });
    if (["done", "failed", "cancelled"].includes(job.state)) {
      return job;
    }
    onPoll?.(job);
    await new Promise((resolve) => window.setTimeout(resolve, POLL_MS));
  }
  return null;
}
