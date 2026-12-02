/**
 * The filter of a list of images, shared by the Data grid and the Label queue: everything, unlabelled,
 * labelled, only the images of one class, only the images with a reference label that measure (the Data
 * grid only), and the two buckets of the review: the images to label (nothing to review) and the suggestions
 * to review (Uncertain first). It is a small object so a page can keep and compare it.
 * @module shell/image-filter
 */

import { readQuery, withQueryKey } from "./routes.js";

/** The most classes one filter holds (the server refuses more with 422). */
export const CLASS_FILTER_MAX = 50;

/** The states of an image of boxes, in the order they are drawn (the same four as `labeling/box_status.py`). */
export const STATUSES = ["to_label", "in_progress", "complete", "no_object"];

/** The key of the route query that keeps the classes of the filter (`#/p/p0001/data?class=c001,c004`). */
export const CLASS_KEY = "class";

/**
 * @typedef {Object} ImageFilter
 * @property {"all"|"unlabeled"|"labeled"|"class"|"reference"|"level"|"to_label"|"review"|"status"} kind - what to show;
 *   `status` is a type of boxes and lists the images in the states of `status`.
 * @property {string[]} [status] - for `status`: the states to show (`to_label`, `in_progress`, `complete`, `no_object`).
 * @property {string[]} classIds - the classes to show (any of them); empty is no class filter. It combines with
 *   the other filters of the list (state, review segment, level, task, job) instead of replacing them, except
 *   `reference` and `marks`, which ignore it.
 * @property {"likely"|"uncertain"|"dont_know"|null} [level] - the level of the suggestion of `level` and, optionally,
 *   of `review` (images nobody labeled).
 * @property {boolean} [includeReference] - `to_label` and `review`: include the images held back because they are
 *   kept to measure (by default they are not in the review and their suggestion is hidden).
 */

/** @type {ImageFilter} */
export const ALL = { kind: "all", classIds: [] };

/**
 * Give a filter the classes the person chose. Classes alone show the labelled images of those classes, so a
 * filter with no segment becomes `class` (and goes back to `all` when the last class is removed); the reference
 * and the marks do not take classes, so choosing a class leaves them; any other filter keeps its kind and level.
 * @param {ImageFilter} filter - the filter now on screen.
 * @param {string[]} ids - the class ids.
 * @returns {ImageFilter} the new filter.
 */
export function withClassIds(filter, ids) {
  const alone = filter.kind === "all" || filter.kind === "class" || filter.kind === "reference" || filter.kind === "marks";
  if (!alone) {
    return { ...filter, classIds: ids };
  }
  return ids.length === 0 ? ALL : { kind: "class", classIds: ids };
}

/**
 * Write the classes of a filter as repeated `class_id` parameters.
 * @param {ImageFilter} filter - the filter.
 * @returns {string} "&class_id=c001&class_id=c004", or "" when the filter has no class.
 */
function classParams(filter) {
  return (filter.classIds ?? []).map((id) => `&class_id=${encodeURIComponent(id)}`).join("");
}

/**
 * Build the query string of `GET /api/projects/{id}/images` for a filter.
 * @param {ImageFilter} filter - the filter.
 * @returns {string} for example "state=unlabeled", "state=all&class_id=c003&class_id=c004", "role=reference" or
 *   "state=all&level=likely"; the classes are added to every kind but `reference` and `marks`.
 */
export function filterQuery(filter) {
  const held = filter.includeReference ? "&include_reference=true" : "";
  const classes = classParams(filter);
  if (filter.kind === "review") {
    return `suggested=true&sort=review${filter.level ? `&level=${encodeURIComponent(filter.level)}` : ""}${held}${classes}`;
  }
  if (filter.kind === "to_label") {
    return `suggested=false${held}${classes}`;
  }
  if (filter.kind === "level" && filter.level) {
    return `state=all&level=${encodeURIComponent(filter.level)}${classes}`;
  }
  if (filter.kind === "status" && (filter.status ?? []).length > 0) {
    return `state=all${filter.status.map((state) => `&status=${encodeURIComponent(state)}`).join("")}${held}${classes}`;
  }
  if (filter.kind === "reference") {
    return "role=reference";
  }
  if (filter.kind === "marks" && filter.marks) {
    return `state=all&marks=${encodeURIComponent(filter.marks)}`;
  }
  return `state=${filter.kind === "class" || filter.kind === "status" ? "all" : filter.kind}${classes}`;
}

/**
 * Tell whether an image with this label belongs in a list with this filter.
 * @param {ImageFilter} filter - the filter.
 * @param {string|null} classId - the class of the image, or null when it has none.
 * @param {boolean} [inEvaluation=false] - true when the image has a reference label that no person has seen.
 * @returns {boolean} true when the image matches (for a level filter: it is still unlabeled; the level itself
 *   is not known here). With classes in the filter a labelled image must have one of them; an image nobody
 *   labelled is in a review list by its suggestion, which is not known here, so it stays.
 */
export function matchesFilter(filter, classId, inEvaluation = false) {
  if (filter.kind === "reference") {
    return inEvaluation;
  }
  if (filter.kind === "unlabeled" || filter.kind === "level" || filter.kind === "to_label" || filter.kind === "review") {
    return classId === null;
  }
  const classes = filter.classIds ?? [];
  if (filter.kind === "labeled") {
    return classId !== null && (classes.length === 0 || classes.includes(classId));
  }
  if (filter.kind === "class") {
    return classId !== null && classes.includes(classId);
  }
  return classes.length === 0 || (classId !== null && classes.includes(classId));
}

/**
 * Give the state of an image of a type of boxes. It is the same table as `box_status` on the server (first match
 * wins): no box, not complete and nothing marked absent is `to_label`; complete with no box is `no_object`;
 * complete with boxes is `complete`; anything else is `in_progress` (objects may be missing, so it is never
 * read as background). A class marked absent is a per-class mark, not a state: only absent marks is in progress.
 * @param {number} boxes - how many boxes the image has.
 * @param {boolean} complete - whether the image is marked complete.
 * @param {number} [absent=0] - how many classes are marked "not here" on it.
 * @returns {"to_label"|"in_progress"|"complete"|"no_object"} the state.
 */
export function boxStatus(boxes, complete, absent = 0) {
  if (complete) {
    return boxes > 0 ? "complete" : "no_object";
  }
  return boxes > 0 || absent > 0 ? "in_progress" : "to_label";
}

/**
 * Tell whether an image of a type of boxes still belongs in a list narrowed by states (after a write: a box was
 * drawn, the image was marked complete or marked as having no object).
 * @param {ImageFilter} filter - the filter.
 * @param {number} boxes - how many boxes the image has.
 * @param {boolean} complete - whether the image is marked complete.
 * @param {number} [absent=0] - how many classes are marked "not here" on it.
 * @returns {boolean} true unless the filter lists states and the image is no longer in one of them.
 */
export function matchesStatus(filter, boxes, complete, absent = 0) {
  if (filter.kind !== "status") {
    return true;
  }
  return (filter.status ?? []).includes(boxStatus(boxes, complete, absent));
}

/**
 * Tell whether an image of a type of boxes belongs in a list narrowed by "Complete", "With boxes" or "Empty".
 * @param {ImageFilter} filter - the filter.
 * @param {number} boxes - how many boxes the image has.
 * @param {boolean} complete - whether the image is marked complete.
 * @returns {boolean} true unless the filter is a mark the image no longer has.
 */
export function matchesMarks(filter, boxes, complete) {
  if (filter.kind !== "marks") {
    return true;
  }
  if (filter.marks === "complete") {
    return complete;
  }
  return filter.marks === "boxes" ? boxes > 0 : boxes === 0 && !complete;
}

/**
 * Compare two lists of classes as sets (the order does not matter).
 * @param {string[]} first - some class ids.
 * @param {string[]} second - some other class ids.
 * @returns {boolean} true when both have the same ids.
 */
function sameClasses(first, second) {
  return first.length === second.length && first.every((id) => second.includes(id));
}

/**
 * Compare two filters.
 * @param {ImageFilter} first - a filter.
 * @param {ImageFilter} second - another filter.
 * @returns {boolean} true when they select the same images.
 */
export function sameFilter(first, second) {
  return (
    first.kind === second.kind &&
    sameClasses(first.classIds ?? [], second.classIds ?? []) &&
    sameClasses(first.status ?? [], second.status ?? []) &&
    (first.level ?? null) === (second.level ?? null) &&
    (first.marks ?? null) === (second.marks ?? null) &&
    Boolean(first.includeReference) === Boolean(second.includeReference)
  );
}

/**
 * Read the classes of the filter from the route query (`?class=c001,c004`).
 * @param {string} hash - `window.location.hash`.
 * @param {Array<{id: string}>} classes - the classes of the project, in their order.
 * @returns {string[]} the ids the project still has, in the order of its classes and without repeats; an id that
 *   was removed or merged is dropped silently; empty when there is none (no class filter).
 */
export function classIdsFromRoute(hash, classes) {
  const wanted = new Set((readQuery(hash)[CLASS_KEY] ?? "").split(",").filter((id) => id !== ""));
  return classes.map((item) => item.id).filter((id) => wanted.has(id)).slice(0, CLASS_FILTER_MAX);
}

/**
 * Give the address that keeps the classes of a filter.
 * @param {string} hash - `window.location.hash`.
 * @param {string[]} classIds - the classes of the filter.
 * @param {Array<{id: string}>} classes - the classes of the project, in their order.
 * @returns {string} the same address with `class=` set in the order of the classes of the project, or without
 *   the key when there is no class.
 */
export function routeWithClasses(hash, classIds, classes) {
  const ordered = classes.map((item) => item.id).filter((id) => classIds.includes(id));
  return withQueryKey(hash, CLASS_KEY, ordered.join(","));
}

/**
 * Keep the classes of a filter in the address of the page, without a new step in the history and without
 * drawing the page again (Data and Label read the same key, so a view set in Data opens the same in Label).
 * @param {ImageFilter} filter - the filter now on screen.
 * @param {Array<{id: string}>} classes - the classes of the project, in their order.
 */
export function keepClassesInRoute(filter, classes) {
  const next = routeWithClasses(window.location.hash, filter.classIds ?? [], classes);
  if (next !== window.location.hash) {
    window.history.replaceState(null, "", next);
  }
}

/** @type {{projectId: string, filter: ImageFilter}|null} */
let requested = null;

/**
 * Ask the Data page to open with a filter (used by a link from another page, for example "Show these images" of
 * a class that is in use). The next Data page of that project takes it, once.
 * @param {string} projectId - the project the filter is for.
 * @param {ImageFilter} filter - the filter to start with.
 */
export function requestFilter(projectId, filter) {
  requested = { projectId, filter };
}

/**
 * Take the filter another page asked for, if it is for this project.
 * @param {string} projectId - the project the Data page shows.
 * @returns {ImageFilter|null} the filter, or null when none was asked for (it is forgotten either way).
 */
export function takeRequestedFilter(projectId) {
  const found = requested;
  requested = null;
  return found !== null && found.projectId === projectId ? found.filter : null;
}

/** @type {{projectId: string, task: number}|null} */
let requestedTask = null;

/**
 * Ask the Data page to open on the images of one task (used by the project page). The next Data page of that
 * project takes it, once.
 * @param {string} projectId - the project the task belongs to.
 * @param {number} task - the task id.
 */
export function requestTask(projectId, task) {
  requestedTask = { projectId, task };
}

/**
 * Take the task another page asked for, if it is for this project.
 * @param {string} projectId - the project the Data page shows.
 * @returns {number|null} the task id, or null when none was asked for (it is forgotten either way).
 */
export function takeRequestedTask(projectId) {
  const found = requestedTask;
  requestedTask = null;
  return found !== null && found.projectId === projectId ? found.task : null;
}

/** @type {{projectId: string, review: {segment: string, level: string|null, includeReference: boolean}}|null} */
let requestedReview = null;

/**
 * Ask the Label screen to open on a segment of the review (used by "Review these in Label" in Data and by the
 * Overview counts). The next Label screen of that project takes it, once.
 * @param {string} projectId - the project.
 * @param {{segment: string, level: string|null, includeReference: boolean}} review - the segment, the level and
 *   whether the images kept to measure are included.
 */
export function requestReview(projectId, review) {
  requestedReview = { projectId, review };
}

/**
 * Take the segment of the review another page asked for, if it is for this project.
 * @param {string} projectId - the project the Label screen shows.
 * @returns {{segment: string, level: string|null, includeReference: boolean}|null} the review state, or null when none
 *   was asked for (it is forgotten either way).
 */
export function takeRequestedReview(projectId) {
  const found = requestedReview;
  requestedReview = null;
  return found !== null && found.projectId === projectId ? found.review : null;
}
