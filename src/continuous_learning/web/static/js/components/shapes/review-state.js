/**
 * The state of a review: one object that every function of the review receives (`s`).
 * @module components/shapes/review-state
 */

import { LEVELS } from "./review-config.js";

/**
 * Make the state of a review: the suggestions of the image on screen, the selection, the answers on their way and what
 * the screen gave.
 * @param {Object} options - what `createMaskReview` received.
 * @returns {Object} the state, shared by every function of the review (the elements are added by `buildReview`).
 */
export function createState(options) {
  return {
    host: options.host,
    projectId: options.projectId,
    type: options.type,
    session: options.session,
    classOf: options.classOf,
    imageId: options.imageId,
    onChange: options.onChange,
    onSaved: options.onSaved,
    onChanged: options.onChanged,
    announce: options.announce,
    onPick: options.onPick ?? noop,
    onHover: options.onHover ?? noop,
    /** The images kept to measure whose suggestions the person asked to see (the others stay blind). */
    revealed: new Set(),
    /** The suggestions of the image on screen, in review order, with `pending` while an answer is on its way. */
    items: [],
    found: null,
    selectedId: null,
    editing: false,
    size: { width: 1, height: 1 },
    /** The class the person chose for a suggestion before answering it: id -> class id. */
    edits: new Map(),
    undoable: new Set(),
    chains: new Map(),
    /** The score under which a suggestion is hidden by the slider (0 shows every one); only with real scores. */
    threshold: 0,
    levels: new Set(options.levels ?? LEVELS),
    hiddenIds: new Set(),
    isolatedClass: null,
    hoverId: null,
  };
}

/** Do nothing (the default of the callbacks the screen may leave out). */
function noop() {}
