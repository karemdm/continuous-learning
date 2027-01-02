/**
 * Put together what two tabs did to the boxes (or the shapes) of one image, when the other tab saved first: what this
 * tab changed since its last save is applied on top of what the other tab saved, box by box (each box keeps its id),
 * and what each tab changed is told in words for the dialog of the conflict. When both tabs added a box under the same
 * id, the one of this tab takes a new id, so both stay.
 * @module components/boxes/box-merge
 */

import { nextBoxId } from "./box-geometry.js";

/**
 * Index the boxes of a state by id.
 * @param {Object} state - a state of the session (`{boxes, complete, absent}`).
 * @returns {Map<string, Object>} the boxes, by id.
 */
function byId(state) {
  return new Map(state.boxes.map((box) => [box.id, box]));
}

/**
 * Tell whether two boxes are the same (place, class, flags, points).
 * @param {Object} a - a box.
 * @param {Object} b - another box.
 * @returns {boolean} true when nothing differs.
 */
function sameBox(a, b) {
  return JSON.stringify(a) === JSON.stringify(b);
}

/**
 * Tell what changed from one state to another: the boxes added, removed and changed, and whether the marks changed.
 * @param {Object} before - the state before.
 * @param {Object} after - the state after.
 * @returns {{added: Object[], removed: Object[], changed: Object[], marks: boolean}} the boxes of each kind of change
 *   (as they are after it, or as they were for a removed one).
 */
export function changesOf(before, after) {
  const old = byId(before);
  const now = byId(after);
  return {
    added: after.boxes.filter((box) => !old.has(box.id)),
    removed: before.boxes.filter((box) => !now.has(box.id)),
    changed: after.boxes.filter((box) => old.has(box.id) && !sameBox(old.get(box.id), box)),
    marks: before.complete !== after.complete || JSON.stringify(before.absent) !== JSON.stringify(after.absent),
  };
}

/**
 * Give a new id to each box this tab added under an id the other tab added too (both tabs take the next free id).
 * @param {Object} base - the state this tab saved last.
 * @param {Object[]} states - the states of this tab (its history and its current state), so a box keeps one new id
 *   in all of them.
 * @param {Object} theirs - the state the server has.
 * @param {Iterable<string>} [seen] - ids used before on this image in this tab (a new id never takes one).
 * @returns {Map<string, string>} the id this tab gave the box, to its new id.
 */
export function renamedIds(base, states, theirs, seen = []) {
  const before = byId(base);
  const server = byId(theirs);
  const boxes = states.flatMap((state) => state.boxes);
  const taken = new Set([...seen, ...before.keys(), ...server.keys(), ...boxes.map((box) => box.id)]);
  const renamed = new Map();
  for (const box of boxes) {
    if (!before.has(box.id) && server.has(box.id) && !renamed.has(box.id)) {
      const id = nextBoxId(taken);
      taken.add(id);
      renamed.set(box.id, id);
    }
  }
  return renamed;
}

/**
 * Apply what this tab changed since its last save (`base` to `mine`) on top of what the other tab saved (`theirs`):
 * a box this tab removed goes, one it added comes, one it changed takes its change (and comes back when the other
 * tab removed it); the marks this tab changed win. Everything else stays as the other tab saved it. A box this tab
 * added under an id the other tab added too comes with a new id (`renamedIds`).
 * @param {Object} base - the state this tab saved last.
 * @param {Object} mine - the state of this tab.
 * @param {Object} theirs - the state the server has.
 * @param {Map<string, string>} [renamed] - the new ids of the boxes of this tab (`renamedIds`); by default those of
 *   `mine` alone.
 * @returns {Object} the boxes and marks of both, with the `rev` of the server.
 */
export function mergeStates(base, mine, theirs, renamed = renamedIds(base, [mine], theirs)) {
  const change = changesOf(base, mine);
  const added = change.added.map((box) => (renamed.has(box.id) ? { ...box, id: renamed.get(box.id) } : box));
  const gone = new Set(change.removed.map((box) => box.id));
  const edited = new Map(change.changed.map((box) => [box.id, box]));
  const boxes = theirs.boxes.filter((box) => !gone.has(box.id)).map((box) => edited.get(box.id) ?? box);
  const present = new Set(boxes.map((box) => box.id));
  const back = [...added, ...change.changed].filter((box) => !present.has(box.id));
  const marks = change.marks ? { complete: mine.complete, absent: mine.absent } : { complete: theirs.complete, absent: theirs.absent };
  return { ...theirs, ...marks, boxes: [...boxes, ...back] };
}
