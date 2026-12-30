/**
 * Values derived from the state of a review: which suggestions are shown, waiting or reachable.
 * @module components/shapes/review-derived
 */

import { deriveReach } from "../review/review-core.js";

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
  return !scored(s) || ((item.score == null || Number(item.score) >= s.threshold) && s.levels.has(item.level));
}

/** The suggestions that wait for an answer, the test of one that is drawn and those the keys can reach. */
export const { waiting, visible, reachable } = deriveReach(shown);

/**
 * Give the class of a suggestion, the one the person chose when they edited it.
 * @param {Object} s - the state of the review.
 * @param {Object} item - the suggestion.
 * @returns {string} the class id.
 */
export function classIdOf(s, item) {
  return s.edits.get(item.id) ?? item.class_id;
}
