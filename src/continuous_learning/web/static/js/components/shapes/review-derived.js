/**
 * Values derived from the state of a review: which suggestions are shown, waiting or reachable.
 * @module components/shapes/review-derived
 */

/** Derived from the state of the review. */
export function scored(s) {
  return s.found?.provides_scores === true;
}

/** Derived from the state of the review. */
export function shown(s, item) {
  return !scored(s) || (Number(item.score ?? 0) >= s.threshold && s.levels.has(item.level));
}

/** Derived from the state of the review. */
export function waiting(s) {
  return s.items.filter((item) => !item.pending && shown(s, item));
}

/** Derived from the state of the review. */
export function visible(s, item) {
  return shown(s, item) && !s.hiddenIds.has(item.id);
}

/** Derived from the state of the review. */
export function reachable(s) {
  return waiting(s).filter((item) => visible(s, item));
}

/** Derived from the state of the review. */
export function classIdOf(s, item) {
  return s.edits.get(item.id) ?? item.class_id;
}
