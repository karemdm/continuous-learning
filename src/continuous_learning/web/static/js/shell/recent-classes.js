/**
 * The classes a person used last in a project, kept in the browser (one list per project), newest first.
 * Storage can be missing or throw, so reads and writes are guarded: without it the list is just empty.
 * @module shell/recent-classes
 */

import { readSetting, writeSetting } from "./store.js";

/** Most classes kept (and shown, and reachable with Shift + 1 to 9). */
export const RECENT_MAX = 9;

/**
 * Name of the setting of a project.
 * @param {string} projectId - the project id.
 * @returns {string} the key.
 */
function keyOf(projectId) {
  return `recent_${projectId}`;
}

/**
 * Read the recent classes of a project.
 * @param {string} projectId - the project id.
 * @returns {string[]} class ids, newest first, at most RECENT_MAX (empty when nothing is saved or it is unreadable).
 */
export function readRecent(projectId) {
  try {
    const saved = JSON.parse(readSetting(keyOf(projectId), "[]"));
    return Array.isArray(saved) ? saved.filter((id) => typeof id === "string").slice(0, RECENT_MAX) : [];
  } catch (error) {
    return [];
  }
}

/**
 * Put a class first in the recent list of a project and save it.
 * @param {string} projectId - the project id.
 * @param {string} classId - the class just used.
 * @returns {string[]} the new list, newest first.
 */
export function pushRecent(projectId, classId) {
  const next = [classId, ...readRecent(projectId).filter((id) => id !== classId)].slice(0, RECENT_MAX);
  writeSetting(keyOf(projectId), JSON.stringify(next));
  return next;
}
