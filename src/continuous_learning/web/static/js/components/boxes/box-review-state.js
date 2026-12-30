/**
 * The state of the review of suggested boxes: one object, built once by `createReviewState`, that every module of the review reads and writes, the constants they share and the questions asked of it (which suggestions are shown, waiting or reachable).
 * @module components/boxes/box-review-state
 */

import { el } from "../../shell/dom.js";
import { typePath } from "../../shell/types.js";
import { createSuggestions } from "../label/label-suggestion.js";
import { deriveReach } from "../review/review-core.js";

const SAME = 1e-6;

/**
 * Make the state of the review of suggested boxes: what it was given and what it keeps (the suggestions of the image
 * on screen, the selection, the changes the person made before answering, the answers on their way).
 * @param {Object} options - what `createBoxReview` was given: `host`, `projectId`, `type`, `session`, `classOf`,
 *   `imageId`, `onChange`, `onSaved`, `onChanged`, `announce`, `onPick` and `onHover`.
 * @returns {Object} the state.
 */
export function createReviewState({ host, projectId, type, session, classOf, imageId, onChange, onSaved, onChanged, announce, onPick, onHover }) {
  return {
    host,
    session,
    classOf,
    imageId,
    onChange,
    onSaved,
    onChanged,
    announce,
    onPick,
    onHover,
    base: typePath(projectId, type),
    reader: createSuggestions({ projectId, type }),
    surface: el("div", { class: "sg-surface" }),
    /** The images kept to measure whose suggestions the person asked to see (the others stay blind). */
    revealed: new Set(),
    /** The suggestions of the image on screen, in review order, with `pending` while an answer is on its way. */
    items: [],
    found: null,
    selectedId: null,
    editing: false,
    size: { width: 1, height: 1 },
    /** Geometry and class the person gave to a suggestion before answering it: id -> `{bbox, class_id}`. */
    edits: new Map(),
    undoable: new Set(),
    chains: new Map(),
    gesture: null,
    /** The score under which a suggestion is hidden by the slider (0 shows every one). */
    threshold: 0,
    /** The levels the toggles of the bar show; a level that is off is hidden like a score under the slider. */
    levels: new Set(["likely", "uncertain"]),
    /** The suggestions the eye of the Shapes list hides (not drawn, not clicked, not walked; still waiting). */
    hiddenIds: new Set(),
    /** The class the Shapes list shows alone (the suggestions of the others are dimmed), or null. */
    isolatedClass: null,
    hoverId: null,
    onDrag: null,
    onDrop: null,
  };
}

/**
 * Tell whether two relative boxes are the same one.
 * @param {number[]} a - `[x, y, w, h]`.
 * @param {number[]} b - `[x, y, w, h]`.
 * @returns {boolean} true when no side differs.
 */
export function sameBox(a, b) {
  return a.every((value, index) => Math.abs(value - b[index]) < SAME);
}

/**
 * Tell whether the slider and the toggles of the levels show a suggestion.
 * @param {Object} s - the state of the review (`createReviewState`).
 * @param {Object} item - the suggestion.
 * @returns {boolean} true when its score and its level pass (a box without a score, on an image kept to measure,
 *   passes the slider).
 */
export function shown(s, item) {
  return (item.score == null || Number(item.score) >= s.threshold) && s.levels.has(item.level);
}

/** The suggestions that wait for an answer, the test of one that is drawn and those the keys can reach. */
export const { waiting, visible, reachable } = deriveReach(shown);

/**
 * Give the boxes under the pointer tests: the reachable suggestions with the box on screen.
 * @param {Object} s - the state of the review (`createReviewState`).
 * @returns {Array<{id: string, bbox: number[]}>} one entry per suggestion.
 */
export function onScreen(s) {
  return reachable(s).map((item) => ({ id: item.id, bbox: boxOf(s, item) }));
}

/**
 * Give the box on screen of a suggestion (the one the person moved, or the suggested one).
 * @param {Object} s - the state of the review (`createReviewState`).
 * @param {Object} item - the suggestion.
 * @returns {number[]} `[x, y, w, h]`.
 */
export function boxOf(s, item) {
  return s.edits.get(item.id)?.bbox ?? item.bbox;
}

/**
 * Give the class on screen of a suggestion (the one the person chose, or the suggested one).
 * @param {Object} s - the state of the review (`createReviewState`).
 * @param {Object} item - the suggestion.
 * @returns {string} the class id.
 */
export function classIdOf(s, item) {
  return s.edits.get(item.id)?.class_id ?? item.class_id;
}

