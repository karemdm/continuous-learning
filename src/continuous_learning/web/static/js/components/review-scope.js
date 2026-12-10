/**
 * The review scope that the Label screens (classes, boxes) and the Data page share: the summary of the three buckets
 * (to label, to review, labeled) of a scope and the filter of a segment of the review.
 * @module components/review-scope
 */

import { api } from "../shell/api.js";
import { ALL, withClassIds } from "../shell/image-filter.js";
import { writeSetting } from "../shell/store.js";
import { scopeQuery } from "./scope-bar.js";

/**
 * Build the query of the summary of the labels of a scope, for some classes.
 * @param {{task: number|null, job: number|null}|null} scope - the scope, or null for the whole project.
 * @param {string[]} classIds - the classes the counts are of (none: every class).
 * @param {boolean} includeHeld - count the images kept to measure too.
 * @returns {URLSearchParams} the query of `GET .../labels/summary`.
 */
export function summaryQuery(scope, classIds, includeHeld) {
  const query = new URLSearchParams(scope ? scopeQuery(scope) : {});
  for (const id of classIds) {
    query.append("class_id", id);
  }
  if (includeHeld) {
    query.set("include_reference", "true");
  }
  return query;
}

/**
 * Read the summary of the labels of a scope (job or task) or of the whole project, for some classes.
 * @param {string} base - the path of the project under its type (`typePath`).
 * @param {{task: number|null, job: number|null}|null} scope - the scope, or null for the whole project.
 * @param {string[]} classIds - the classes the counts are of (none: every class).
 * @param {boolean} [includeHeld=false] - count the images kept to measure too.
 * @returns {Promise<Object|null>} the summary (`suggestions`, `status`...), or null when it could not be read.
 */
export async function readLabelSummary(base, scope, classIds, includeHeld = false) {
  try {
    return await api(`${base}/labels/summary?${summaryQuery(scope, classIds, includeHeld)}`, { quiet: true });
  } catch (error) {
    return null;
  }
}

/**
 * Build the filter of a segment of the review (the segments add up to every image of the scope).
 * @param {{classIds: string[], includeHeld: boolean, order: string}} s - the state of the screen.
 * @param {"to_label"|"review"|"labeled"} segment - the segment.
 * @param {string|null} [level] - the level of "Suggestions to review", or null for all.
 * @param {string|null} [status] - under "Labeled": one state of the images, or null for all.
 * @returns {Object} the filter of the queue.
 */
export function segmentFilter(s, segment, level = null, status = null) {
  if (segment === "labeled" && status) {
    return { kind: "status", classIds: s.classIds, status: [status], includeReference: s.includeHeld };
  }
  return { kind: segment, classIds: s.classIds, level, includeReference: s.includeHeld, order: s.order };
}

/**
 * Show the images of a state of the review filter on a Label screen: the toggle of the images kept to measure, the
 * order (remembered), the filter bar and the queue follow it.
 * @param {Object} s - the state of the screen (`classIds`, `includeHeld`, `order`, `orderKey`, `filters`, `queue`).
 * @param {{segment: string|null, level: string|null, status?: string|null, includeReference: boolean, order: string}}
 *   state - the review filter.
 * @returns {boolean} true when the toggle of the images kept to measure changed (the summary must be read again).
 */
export function showSegment(s, state) {
  const held = state.includeReference !== s.includeHeld;
  s.includeHeld = state.includeReference;
  if (state.order !== s.order) {
    s.order = state.order;
    writeSetting(s.orderKey, s.order);
  }
  s.filter = state.segment === null ? withClassIds(ALL, s.classIds) : segmentFilter(s, state.segment, state.level, state.status ?? null);
  s.filters.set(s.filter);
  s.queue.reload(s.filter);
  return held;
}
