/**
 * The mask tools of the Label editor on the selected shapes, each one undo step: Merge (`J`) turns two or more
 * selected polygons or masks of one class into one mask, and Split (`Shift+J`) cuts the selected mask into one mask per
 * separate piece. The merged mask keeps the id, the place in the list and the track of the first of them, so the server
 * keeps its provenance as for any edit (a model's object becomes `corrected`). The parts of a split mask are separate
 * objects: every part drops the track, the largest keeps the id, and a new part made from a model's object is
 * `corrected`, so a bulk-accepted guess never comes back as a person's object.
 * @module components/shapes/mask-actions
 */

import { nextBoxId } from "../boxes/box-editor.js";
import { bitsExtent } from "./mask-pixels.js";
import { pieceCount } from "./mask-pieces.js";
import { mergeBits, splitBits } from "./mask-tools.js";
import { polygonBits } from "./polygon-convert.js";
import { commitSelecting } from "./polygon-edit.js";
import { maskBits } from "./polygon-group.js";
import { say } from "./polygon-query.js";

/** The kinds of shape the mask tools take. */
const KINDS = new Set(["polygon", "mask"]);

/**
 * Give the selected shapes in the order of the list.
 * @param {Object} s - the state of the editor.
 * @returns {Object[]} the shapes.
 */
function selectedShapes(s) {
  return s.shapes.filter((shape) => s.group.has(shape.id));
}

/**
 * Tell whether Merge can take the selection: two or more polygons or masks, all of one class.
 * @param {Object} s - the state of the editor.
 * @returns {boolean} true when they can be merged.
 */
export function canMerge(s) {
  const picked = selectedShapes(s);
  return picked.length > 1 && picked.every((shape) => KINDS.has(shape.kind) && shape.class_id === picked[0].class_id);
}

/**
 * Give the pixels of a polygon or a mask on the working grid.
 * @param {Object} s - the state of the editor.
 * @param {Object} shape - the shape.
 * @returns {Object|null|undefined} the bits; null for a polygon too small for a pixel, undefined while a stored mask is
 *   read.
 */
function shapeBits(s, shape) {
  return shape.kind === "polygon" ? polygonBits(shape, s.layer.grid()) : maskBits(s, shape);
}

/**
 * Give the provenance of a shape a person edited: a model's object becomes `corrected`, as the server does.
 * @param {Object} shape - the shape before the edit.
 * @returns {string} the provenance.
 */
function editedSource(shape) {
  return shape.source === "confirmed" || shape.source === "accepted_batch" ? "corrected" : shape.source ?? "human";
}

/**
 * Make the mask that merges some shapes: the id, the class and the track of the first, the provenance it takes when
 * a person edits it.
 * @param {Object[]} picked - the shapes, the first one kept.
 * @param {Object} bits - the pixels of the union.
 * @returns {Object} the mask.
 */
function mergedMask(picked, bits) {
  const [first] = picked;
  const made = { id: first.id, kind: "mask", class_id: first.class_id, source: editedSource(first), bits, ...bitsExtent(bits) };
  const track = picked.find((shape) => shape.track)?.track;
  return track ? { ...made, track } : made;
}

/**
 * Merge the selected polygons and masks of one class into one mask (one undo step); it stays selected.
 * @param {Object} s - the state of the editor.
 * @returns {boolean} true when they were merged.
 */
export function mergeSelected(s) {
  const picked = selectedShapes(s);
  if (picked.length < 2) {
    say(s, "ui.shapes.merge.few");
    return false;
  }
  if (!canMerge(s)) {
    say(s, "ui.shapes.merge.classes");
    return false;
  }
  const all = picked.map((shape) => shapeBits(s, shape));
  if (all.includes(undefined)) {
    say(s, "ui.brush.loading");
    return false;
  }
  const bits = mergeBits(all.filter(Boolean));
  if (bits === null) {
    say(s, "ui.shapes.convert_empty");
    return false;
  }
  const merged = mergedMask(picked, bits);
  const gone = new Set(picked.slice(1).map((shape) => shape.id));
  const next = s.shapes.filter((shape) => !gone.has(shape.id)).map((shape) => (shape.id === merged.id ? merged : shape));
  commitSelecting(s, next, "merge", merged.id);
  say(s, "ui.shapes.merged");
  return true;
}

/**
 * Give the selected mask with its pixels when it is in several pieces.
 * @param {Object} s - the state of the editor.
 * @returns {{mask: Object, bits: Object}|null} the mask and its bits, or null.
 */
function maskInPieces(s) {
  if (s.group.size !== 1) {
    return null;
  }
  const mask = s.shapes.find((shape) => shape.id === s.selectedId);
  const bits = mask?.kind === "mask" ? maskBits(s, mask) : null;
  return bits && pieceCount(bits) > 1 ? { mask, bits } : null;
}

/**
 * Tell whether Split can take the selection: one mask in several pieces.
 * @param {Object} s - the state of the editor.
 * @returns {boolean} true when it can be split.
 */
export function canSplit(s) {
  return maskInPieces(s) !== null;
}

/**
 * Cut the selected mask into one mask per piece (one undo step): the largest keeps the id and stays selected, the
 * others follow it in the list; none keeps the track.
 * @param {Object} s - the state of the editor.
 * @returns {boolean} true when it was split.
 */
export function splitSelected(s) {
  const found = maskInPieces(s);
  if (found === null) {
    say(s, "ui.shapes.split.none");
    return false;
  }
  const { mask } = found;
  const source = editedSource(mask);
  const parts = splitBits(found.bits).map((bits, at) => {
    const id = at === 0 ? mask.id : nextBoxId(s.taken);
    s.taken.add(id);
    return { id, kind: "mask", class_id: mask.class_id, source, bits, ...bitsExtent(bits) };
  });
  commitSelecting(s, s.shapes.flatMap((shape) => (shape.id === mask.id ? parts : [shape])), "split", mask.id);
  say(s, "ui.shapes.split_into", { count: parts.length });
  return true;
}
