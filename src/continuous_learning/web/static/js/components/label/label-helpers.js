/**
 * Pure helpers of the Label screen: the keys it reacts to and the reading of its scope.
 * @module components/label/label-helpers
 */

import { api, ApiError } from "../../shell/api.js";
import { keyIs } from "../../shell/key-catalog.js";

/**
 * Tell whether a key press is a letter (the start of a class name typed without opening the search first).
 * @param {KeyboardEvent} event - the key press.
 * @returns {boolean} true for a single letter, with or without Shift.
 */
export function isLetter(event) {
  return event.key.length === 1 && /^\p{L}$/u.test(event.key);
}

/**
 * Tell whether a key press is the accept key (A). It stays the accept key while the suggestion is still loading
 * or when there is none: it then does nothing, instead of starting a class search that the next Enter would
 * pick as a class the person never chose.
 * @param {KeyboardEvent} event - the key press.
 * @returns {boolean} true for A without Shift.
 */
export function isAcceptKey(event) {
  return keyIs("label.accept", event);
}

/**
 * Read the task (and its jobs) the screen is scoped to.
 * @param {string} projectId - the project.
 * @param {string} type - the annotation type (the jobs come with the labeled count of it).
 * @param {{task: number, job: number|null}} scope - what the address names.
 * @returns {Promise<{task: Object, jobs: number[], states: Object<number, string>}>} the task, the job numbers of it
 *   and the state of each job (`new`, `in_progress` or `done`).
 * @throws {ApiError} when the task does not exist, or the job is not one of its jobs (`task_job_not_found`).
 */
export async function readScope(projectId, type, scope) {
  const route = `/api/projects/${projectId}/tasks/${scope.task}`;
  const task = await api(`${route}?type=${encodeURIComponent(type)}`, { quiet: true });
  const listing = await api(`${route}/jobs?type=${encodeURIComponent(type)}`, { quiet: true });
  if (scope.job !== null && !listing.jobs.some((job) => job.n === scope.job)) {
    throw new ApiError(404, "task_job_not_found", { job: scope.job, jobs: listing.jobs.length }, "");
  }
  return { task, jobs: listing.jobs.map((job) => job.n), states: Object.fromEntries(listing.jobs.map((job) => [job.n, job.state ?? "new"])) };
}
