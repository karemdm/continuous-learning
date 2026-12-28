/**
 * The calls of Curation to the server (`/api/projects/{id}/curation/...`), one function each, so the screens never
 * build a path. Every call is quiet: the screen shows its own message when a part cannot be read. A call that
 * takes a list of images sends it in the pieces the API takes and answers once for the whole list.
 * @module components/curation/curation-api
 */

import { readSetting, writeSetting } from "../../shell/store.js";
import { ApiError, api } from "../../shell/api.js";
import { answersInPieces, sendInPieces } from "../selected-images.js";

/** The images a role switch confirms in one call: each one is written, so a big switch goes in pieces to show progress. */
const ROLE_PIECE = 500;
const SUMMARY_COUNTS = ["count", "taught", "measure", "in_progress", "unlabeled", "suggested"];

/**
 * Read a part of Curation, or null when the server cannot say.
 * @param {string} path - the address.
 * @returns {Promise<Object|null>} the answer, or null after a failure (the part is left out).
 */
async function readPart(path) {
  try {
    return await api(path, { quiet: true });
  } catch {
    return null;
  }
}

/**
 * Read the health findings of a scope, counted by the server (each tile, each threshold), with a page of the rows
 * of one tile.
 * @param {string} projectId - the project.
 * @param {Object<string, number>} limits - the thresholds of the health filters.
 * @param {number|null} task - the task of the scope, or null for all.
 * @param {string|null} [tile] - the tile whose rows to read, or null for none.
 * @param {number} [offset] - the first row of the page.
 * @param {boolean} [withIds] - also read the ids of every row of the tile (`ids`).
 * @returns {Promise<Object|null>} the answer, or null when it cannot be read.
 */
export function readHealth(projectId, limits, task, tile = null, offset = 0, withIds = false) {
  const query = new URLSearchParams(Object.entries(limits).map(([key, value]) => [key, String(value)]));
  if (task !== null) {
    query.set("task", String(task));
  }
  if (tile !== null) {
    query.set("tile", tile);
    query.set("offset", String(offset));
    if (withIds) {
      query.set("ids", "true");
      query.set("limit", "1");
    }
  }
  return readPart(`/api/projects/${projectId}/curation/health?${query}`);
}

/**
 * Read the health tiles that flag some images (the chips of the images shown), at the thresholds of the screen.
 * @param {string} projectId - the project.
 * @param {Object<string, number>} limits - the thresholds of the health filters.
 * @param {string[]} ids - the images, at most as many as the image list takes.
 * @returns {Promise<Object|null>} the answer (`flagged`: image id to its tiles), or null when it cannot be read.
 */
export function readHealthFlags(projectId, limits, ids) {
  const query = new URLSearchParams(Object.entries(limits).map(([key, value]) => [key, String(value)]));
  query.set("ids", ids.join(","));
  return readPart(`/api/projects/${projectId}/curation/health/flags?${query}`);
}

/**
 * Read the duplicates, similar images and leaks of a scope, counted by the server, with a page of the groups of one
 * check.
 * @param {string} projectId - the project.
 * @param {string} type - the annotation type.
 * @param {number|null} task - the task of the scope, or null for all.
 * @param {string|null} [check] - `leaks`, `duplicates` or `similar` whose groups to read, or null for none.
 * @param {number} [offset] - the first group of the page.
 * @returns {Promise<Object|null>} the answer, or null when it cannot be read.
 */
export function readFindings(projectId, type, task, check = null, offset = 0) {
  const query = new URLSearchParams({ type });
  if (task !== null) {
    query.set("task", String(task));
  }
  if (check !== null) {
    query.set("check", check);
    query.set("offset", String(offset));
  }
  return readPart(`/api/projects/${projectId}/curation/findings?${query}`);
}

/**
 * Read the leaks and duplicates some images are part of (the chips of the images shown).
 * @param {string} projectId - the project.
 * @param {string} type - the annotation type.
 * @param {string[]} ids - the images, at most as many as the image list takes.
 * @returns {Promise<Object|null>} the answer (`flagged`: image id to `leak` and `duplicate`), or null.
 */
export function readFindingFlags(projectId, type, ids) {
  const query = new URLSearchParams({ type, ids: ids.join(",") });
  return readPart(`/api/projects/${projectId}/curation/findings/flags?${query}`);
}

/**
 * Read the possible mislabels of a scope, counted by the server, with a page of them. A large type whose labels
 * changed is checked again by a job (`job`); meanwhile the answer is the previous check (`stale`), or none yet
 * (`reason: "checking"`).
 * @param {string} projectId - the project.
 * @param {string} type - the annotation type.
 * @param {number|null} task - the task of the scope, or null for all.
 * @param {number} [offset] - the first suspect of the page.
 * @returns {Promise<Object|null>} the answer, or null when it cannot be read.
 */
export function readLabelCheck(projectId, type, task, offset = 0) {
  const query = new URLSearchParams({ type });
  if (task !== null) {
    query.set("task", String(task));
  }
  if (offset > 0) {
    query.set("offset", String(offset));
  }
  return readPart(`/api/projects/${projectId}/curation/label-check?${query}`);
}

/**
 * Read the class the label check suggests for some images (the chips of the images shown).
 * @param {string} projectId - the project.
 * @param {string} type - the annotation type.
 * @param {string[]} ids - the images, at most as many as the image list takes.
 * @returns {Promise<Object|null>} the answer (`flagged`: image id to the suggested class), or null.
 */
export function readLabelCheckFlags(projectId, type, ids) {
  const query = new URLSearchParams({ type, ids: ids.join(",") });
  return readPart(`/api/projects/${projectId}/curation/label-check/flags?${query}`);
}

/**
 * Read the base of every part of the screen at once.
 * @param {string} projectId - the project.
 * @param {string} type - the annotation type.
 * @param {Object<string, number>} limits - the thresholds of the health filters.
 * @param {number|null} [task] - the task of the scope, or null for all.
 * @returns {Promise<{findings: Object|null, labelCheck: Object|null, health: Object|null}>} the parts.
 */
export async function readCuration(projectId, type, limits, task = null) {
  const [findings, labelCheck, health] = await Promise.all([
    readFindings(projectId, type, task),
    readLabelCheck(projectId, type, task),
    readHealth(projectId, limits, task),
  ]);
  return { findings, labelCheck, health };
}

/**
 * Read a page of the excluded images, of one task or of the whole project.
 * @param {string} projectId - the project.
 * @param {string} type - the annotation type.
 * @param {number|null} task - the task of the scope, or null for all.
 * @param {number} offset - the position of the first image, from 0.
 * @param {number} limit - the images of the page.
 * @returns {Promise<{total: number, items: Object[]}|null>} the page and the total, or null after a failure.
 */
export function readExcludedPage(projectId, type, task, offset, limit) {
  const query = new URLSearchParams({ image_state: "excluded", type, offset: String(offset), limit: String(limit) });
  if (task !== null) {
    query.set("task", String(task));
  }
  return readPart(`/api/projects/${projectId}/images?${query}`);
}

/**
 * Ask the server for the diverse picks.
 * @param {string} projectId - the project.
 * @param {string} type - the annotation type.
 * @param {number} count - how many images.
 * @param {number|null} task - the task scope, or null.
 * @returns {Promise<Object>} the picks answer.
 */
export function readPicks(projectId, type, count, task) {
  const scope = task === null ? "" : `&task=${task}`;
  return api(`/api/projects/${projectId}/curation/picks?type=${type}&count=${count}${scope}`, { quiet: true });
}

/**
 * Queue the health job.
 * @param {string} projectId - the project.
 * @param {boolean} [byApp=false] - true when the tab queues it by itself, not a person (Activity says so).
 * @returns {Promise<Object>} the job.
 */
export function startHealth(projectId, byApp = false) {
  return api(`/api/projects/${projectId}/curation/health${byApp ? "?by_app=true" : ""}`, { method: "POST", quiet: true });
}

/**
 * Join the summaries of the pieces of a selection into the summary of the whole selection.
 * @param {Object[]} summaries - the summary of each piece.
 * @returns {Object} the summary: the counts added up, the classes and the images per task of every piece.
 */
function joinSummaries(summaries) {
  const joined = { ...Object.fromEntries(SUMMARY_COUNTS.map((key) => [key, 0])), classes: [], tasks: {} };
  for (const summary of summaries) {
    SUMMARY_COUNTS.forEach((key) => { joined[key] += summary[key]; });
    joined.classes.push(...summary.classes);
    Object.entries(summary.tasks).forEach(([task, count]) => { joined.tasks[task] = (joined.tasks[task] ?? 0) + count; });
  }
  joined.classes = [...new Set(joined.classes)];
  return joined;
}

/**
 * Read what a list of images holds (the summary of a selection) without loading its images.
 * @param {string} projectId - the project.
 * @param {string} type - the annotation type.
 * @param {string[]} ids - the images.
 * @param {number|null} task - the task of the scope (the images of other tasks are left out), or null for all.
 * @returns {Promise<{summary: Object, ids: string[]}>} the summary and the ids that are still active and in the
 *   scope.
 */
export async function readSelectionSummary(projectId, type, ids, task) {
  const path = `/api/projects/${projectId}/curation/selection`;
  const answers = await answersInPieces(ids, (piece) => api(path, { method: "POST", body: { ids: piece, type, task, limit: 1 }, quiet: true }));
  return { summary: joinSummaries(answers.map((answer) => answer.summary)), ids: answers.flatMap((answer) => answer.ids) };
}

/**
 * Exclude images from learning and measuring.
 * @param {string} projectId - the project.
 * @param {string[]} ids - the images.
 * @param {string} reason - `duplicate`, `blurry`, `unusable`, `off_topic` or `other`.
 * @returns {Promise<{ids: string[]}>} the images excluded now.
 */
export async function excludeImages(projectId, ids, reason) {
  const path = `/api/projects/${projectId}/images/exclude`;
  return { ids: await sendInPieces(ids, async (piece) => (await api(path, { method: "POST", body: { ids: piece, reason }, quiet: true })).ids) };
}

/**
 * Move images to the trash of the project (Data lists them there and can restore them), or bring them back.
 * @param {string} projectId - the project.
 * @param {string[]} ids - the images (a group: a few).
 * @param {boolean} [back] - true to bring them back from the trash.
 * @returns {Promise<{ids: string[]}>} the images moved now.
 */
export function trashImages(projectId, ids, back = false) {
  const path = `/api/projects/${projectId}/images/trash${back ? "/restore" : ""}`;
  return api(path, { method: "POST", body: { ids }, quiet: true });
}

/**
 * Bring excluded images back.
 * @param {string} projectId - the project.
 * @param {string[]|null} ids - the images, or null for every excluded image of the scope.
 * @param {number|null} [task] - with no ids, the task whose excluded images come back (null: every task).
 * @returns {Promise<{ids: string[]}>} the images that are active again.
 */
export async function restoreImages(projectId, ids, task = null) {
  const path = `/api/projects/${projectId}/images/restore`;
  if (ids === null) {
    return api(path, { method: "POST", body: task === null ? {} : { task }, quiet: true });
  }
  return { ids: await sendInPieces(ids, async (piece) => (await api(path, { method: "POST", body: { ids: piece }, quiet: true })).ids) };
}

/**
 * Send images to the review queue.
 * @param {string} projectId - the project.
 * @param {string} type - the annotation type.
 * @param {string[]} ids - the images.
 * @returns {Promise<{queued: number, skipped: string[]}>} how many images the queue holds now and the ids that had no
 *   suggestion.
 */
export async function sendToReview(projectId, type, ids) {
  const path = `/api/projects/${projectId}/curation/review`;
  const answers = await answersInPieces(ids, (piece) => api(path, { method: "POST", body: { ids: piece, type }, quiet: true }));
  return { queued: answers.at(-1).queued, skipped: answers.flatMap((answer) => answer.skipped) };
}

/**
 * Ask what a role switch would change, or make it.
 * @param {string} projectId - the project.
 * @param {string} type - the annotation type.
 * @param {string[]} ids - the images.
 * @param {string} role - `teach` or `measure`.
 * @param {boolean} confirm - false only asks, true makes the change (in pieces of `ROLE_PIECE`: every image
 *   written takes a moment).
 * @param {Function|null} [onProgress] - called with the number of images done after each piece.
 * @returns {Promise<Object>} the answer of `curation/role` for every image: `changes` and `leaving_measure` added
 *   up, the `versions` and the `failed` images of every piece.
 */
export async function switchRole(projectId, type, ids, role, confirm, onProgress = null) {
  const path = `/api/projects/${projectId}/curation/role`;
  const options = confirm ? { size: ROLE_PIECE, onPiece: onProgress } : {};
  const answers = await answersInPieces(ids, (piece) => api(path, { method: "POST", body: { ids: piece, type, role, confirm }, quiet: true }), options);
  const joined = { ...answers[0], versions: [...new Set(answers.flatMap((answer) => answer.versions))] };
  joined.changes = answers.reduce((sum, answer) => sum + answer.changes, 0);
  joined.leaving_measure = answers.reduce((sum, answer) => sum + answer.leaving_measure, 0);
  return confirm ? { ...joined, failed: answers.flatMap((answer) => answer.failed ?? []) } : joined;
}

/**
 * Give the key under which the number of diverse picks asked for is kept, per project and type.
 * @param {string} projectId - the project.
 * @param {string} type - the annotation type.
 * @returns {string} the key.
 */
function picksKey(projectId, type) {
  return `curation_picks.${projectId}.${type}`;
}

/**
 * Read how many diverse picks were asked for last, so the picks come back after a reload.
 * @param {string} projectId - the project.
 * @param {string} type - the annotation type.
 * @returns {number|null} the number, or null when none was asked for in this project and type.
 */
export function savedPickCount(projectId, type) {
  const count = Number(readSetting(picksKey(projectId, type)));
  return Number.isInteger(count) && count > 0 ? count : null;
}

/**
 * Keep how many diverse picks were asked for.
 * @param {string} projectId - the project.
 * @param {string} type - the annotation type.
 * @param {number} count - the number.
 */
export function savePickCount(projectId, type, count) {
  writeSetting(picksKey(projectId, type), String(count));
}

/**
 * Read the diverse picks again when some were asked for (also before a reload of the page), so they stay
 * until the images change and leave out the images labeled since.
 * @param {Object} s - the state of the tab.
 * @returns {Promise<void>} resolves when read (the picks stay as they were when the server cannot answer).
 */
export async function refreshPicks(s) {
  const count = s.pickCount ?? savedPickCount(s.project.id, s.project.type);
  if (count === null) {
    return;
  }
  s.pickCount = count;
  try {
    s.picks = await readPicks(s.project.id, s.project.type, count, s.task);
  } catch (error) {
    if (!(error instanceof ApiError)) {
      throw error;
    }
  }
}
