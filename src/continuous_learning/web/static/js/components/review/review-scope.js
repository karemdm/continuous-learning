/**
 * The review scope that the Label screens (classes, boxes) and the Data page share: the summary of the three buckets
 * (to label, to review, labeled) of a scope and the filter of a segment of the review.
 * @module components/review/review-scope
 */

import { api } from "../../shell/api.js";
import { ALL, CHECKING, ISSUES, withClassIds, statusSegment } from "../../shell/image-filter.js";
import { writeSetting } from "../../shell/store.js";
import { checkFilter } from "../label/label-check.js";
import { scopeQuery } from "../scope-bar.js";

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
 * Give the filter a Label screen starts with when another page asked for it (`takeRequestedReview`).
 * @param {Object} s - the state of the screen (`classIds`, `includeHeld`, `order`).
 * @param {{segment: string|null, level: string|null, check?: string, issues?: boolean}} asked - what was asked; a
 *   null segment is every image (the **Open in Label** of the image viewer of Data); `check` starts "Check labels"
 *   on that choice of images (`all` or `flagged`, the link of Overview; `classes`, the classes of the address, when
 *   it kept the walk); `issues` lists the images with geometry issues (boxes and shapes only: `geometry`).
 * @param {boolean} [geometry=false] - true on a screen with the geometry filter.
 * @returns {Object} the filter.
 */
export function askedFilter(s, asked, geometry = false) {
  if (asked.check) {
    return checkFilter(asked.check, s.classIds ?? []);
  }
  if (asked.issues && geometry) {
    return { kind: ISSUES, classIds: s.classIds ?? [] };
  }
  return asked.segment === null ? withClassIds(ALL, s.classIds) : segmentFilter(s, asked.segment, asked.level ?? null);
}

/**
 * Give the segment of the review filter that shows a filter of the queue.
 * @param {{kind: string}} filter - the filter of the queue.
 * @returns {string|null} `labeled` for the states Complete and No object, `to_label` for In progress (an image in
 *   progress is still to label), null for every image (with or without classes), for "Check labels" and for the
 *   geometry filter, else the kind of the filter.
 */
export function reviewSegment(filter) {
  if (filter.kind === "status") {
    return statusSegment(filter);
  }
  return ["all", "class", CHECKING, ISSUES].includes(filter.kind) ? null : filter.kind;
}

/**
 * Give the image a Label screen opens first when another page asked for one.
 * @param {{imageId?: string, index?: number}|null} asked - what was asked (`takeRequestedReview`, or the place kept in
 *   the address with the position of the image).
 * @returns {{id: string, index: number}|null} the image to select in the first list (`keep` of the queue: the image
 *   now at its position when it left the list), or null.
 */
export function askedImage(asked) {
  return asked?.imageId ? { id: asked.imageId, index: asked.index ?? 0 } : null;
}

/**
 * Show the images of a state of the review filter on a Label screen: the toggle of the images kept to measure, the
 * order (remembered), the filter bar and the queue follow it.
 * @param {Object} s - the state of the screen (`classIds`, `includeHeld`, `order`, `orderKey`, `filters`, `queue`).
 * @param {{segment: string|null, level: string|null, status?: string|null, includeReference: boolean, order: string}}
 *   state - the review filter.
 * @param {{id: string, index: number}|null} [keep] - the image to open in the new list (`queue.reload`), else its first.
 * @returns {boolean} true when the toggle of the images kept to measure changed (the summary must be read again).
 */
export function showSegment(s, state, keep = null) {
  const held = state.includeReference !== s.includeHeld;
  s.includeHeld = state.includeReference;
  if (state.order !== s.order) {
    s.order = state.order;
    writeSetting(s.orderKey, s.order);
  }
  s.filter = state.segment === null ? withClassIds(ALL, s.classIds) : segmentFilter(s, state.segment, state.level, state.status ?? null);
  s.filters.set(s.filter);
  s.queue.reload(s.filter, keep);
  return held;
}

/**
 * "Show everything" of the review filter on a Label screen: every image, with the classes chosen.
 * @param {Object} s - the state of the screen (`classIds`, `reviewFilter`, `filters`, `queue`).
 */
export function showEverything(s) {
  s.filter = withClassIds(ALL, s.classIds);
  s.reviewFilter.set({ segment: null, level: null });
  s.filters.set(s.filter);
  s.queue.reload(s.filter);
}
