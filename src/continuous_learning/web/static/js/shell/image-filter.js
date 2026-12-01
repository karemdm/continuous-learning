/**
 * The filter of a list of images, shared by the Data grid and the Label queue: everything, unlabelled,
 * labelled, only the images of one class, only the images with a reference label that measure (the Data
 * grid only), and the two buckets of the review: the images to label (nothing to review) and the suggestions
 * to review (Uncertain first). It is a small object so a page can keep and compare it.
 * @module shell/image-filter
 */

/**
 * @typedef {Object} ImageFilter
 * @property {"all"|"unlabeled"|"labeled"|"class"|"reference"|"level"|"to_label"|"review"} kind - what to show.
 * @property {string|null} classId - the class of `class`.
 * @property {"likely"|"uncertain"|"dont_know"|null} [level] - the level of the suggestion of `level` and, optionally,
 *   of `review` (images nobody labeled).
 * @property {boolean} [includeReference] - `to_label` and `review`: include the images held back because they are
 *   kept to measure (by default they are not in the review and their suggestion is hidden).
 */

/** @type {ImageFilter} */
export const ALL = { kind: "all", classId: null };

/**
 * Build the query string of `GET /api/projects/{id}/images` for a filter.
 * @param {ImageFilter} filter - the filter.
 * @returns {string} for example "state=unlabeled", "state=all&class_id=c003", "role=reference" or
 *   "state=all&level=likely".
 */
export function filterQuery(filter) {
  const held = filter.includeReference ? "&include_reference=true" : "";
  if (filter.kind === "review") {
    return `suggested=true&sort=review${filter.level ? `&level=${encodeURIComponent(filter.level)}` : ""}${held}`;
  }
  if (filter.kind === "to_label") {
    return `suggested=false${held}`;
  }
  if (filter.kind === "level" && filter.level) {
    return `state=all&level=${encodeURIComponent(filter.level)}`;
  }
  if (filter.kind === "reference") {
    return "role=reference";
  }
  if (filter.kind === "marks" && filter.marks) {
    return `state=all&marks=${encodeURIComponent(filter.marks)}`;
  }
  if (filter.kind === "class" && filter.classId) {
    return `state=all&class_id=${encodeURIComponent(filter.classId)}`;
  }
  return `state=${filter.kind === "class" ? "all" : filter.kind}`;
}

/**
 * Tell whether an image with this label belongs in a list with this filter.
 * @param {ImageFilter} filter - the filter.
 * @param {string|null} classId - the class of the image, or null when it has none.
 * @param {boolean} [inEvaluation=false] - true when the image has a reference label that no person has seen.
 * @returns {boolean} true when the image matches (for a level filter: it is still unlabeled; the level itself
 *   is not known here).
 */
export function matchesFilter(filter, classId, inEvaluation = false) {
  if (filter.kind === "reference") {
    return inEvaluation;
  }
  if (filter.kind === "unlabeled" || filter.kind === "level" || filter.kind === "to_label" || filter.kind === "review") {
    return classId === null;
  }
  if (filter.kind === "labeled") {
    return classId !== null;
  }
  if (filter.kind === "class") {
    return classId === filter.classId;
  }
  return true;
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
 * Compare two filters.
 * @param {ImageFilter} first - a filter.
 * @param {ImageFilter} second - another filter.
 * @returns {boolean} true when they select the same images.
 */
export function sameFilter(first, second) {
  return (
    first.kind === second.kind &&
    first.classId === second.classId &&
    (first.level ?? null) === (second.level ?? null) &&
    (first.marks ?? null) === (second.marks ?? null) &&
    Boolean(first.includeReference) === Boolean(second.includeReference)
  );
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
