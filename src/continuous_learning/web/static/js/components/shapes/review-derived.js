/**
 * Values derived from the state of a review: which suggestions are shown, waiting or reachable.
 * @module components/shapes/review-derived
 */

/**
 * Tell whether the suggestions of the version carry a score (the threshold and the levels then filter them).
 * @param {Object} s - the state of the review.
 * @returns {boolean} true when the version gives scores.
 */
export function scored(s) {
  return s.found?.provides_scores === true;
}

/**
 * Tell whether a suggestion passes the threshold and the levels chosen (all pass when there are no scores).
 * @param {Object} s - the state of the review.
 * @param {Object} item - the suggestion.
 * @returns {boolean} true when it is shown.
 */
export function shown(s, item) {
  return !scored(s) || (Number(item.score ?? 0) >= s.threshold && s.levels.has(item.level));
}

/**
 * List the suggestions still waiting for an answer that pass the threshold and the levels.
 * @param {Object} s - the state of the review.
 * @returns {Object[]} the suggestions.
 */
export function waiting(s) {
  return s.items.filter((item) => !item.pending && shown(s, item));
}

/**
 * Tell whether a suggestion is shown and not hidden by the person.
 * @param {Object} s - the state of the review.
 * @param {Object} item - the suggestion.
 * @returns {boolean} true when it is drawn.
 */
export function visible(s, item) {
  return shown(s, item) && !s.hiddenIds.has(item.id);
}

/**
 * List the suggestions the person can walk through: waiting and visible.
 * @param {Object} s - the state of the review.
 * @returns {Object[]} the suggestions.
 */
export function reachable(s) {
  return waiting(s).filter((item) => visible(s, item));
}

/**
 * Give the class of a suggestion, the one the person chose when they edited it.
 * @param {Object} s - the state of the review.
 * @param {Object} item - the suggestion.
 * @returns {string} the class id.
 */
export function classIdOf(s, item) {
  return s.edits.get(item.id) ?? item.class_id;
}
