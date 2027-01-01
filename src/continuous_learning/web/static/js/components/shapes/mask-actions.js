/**
 * The mask tools of the Label editor on the selected shapes, each one undo step: Merge (`J`) turns two or more
 * selected polygons or masks of one class into one mask. The merged mask keeps the id, the place in the list and the
 * track of the first of them, so the server keeps its provenance as for any edit (a model's object becomes
 * `corrected`).
 * @module components/shapes/mask-actions
 */

import { bitsExtent } from "./mask-pixels.js";
import { mergeBits } from "./mask-tools.js";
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
 * Make the mask that merges some shapes: the id, the class and the track of the first, the provenance it takes when
 * a person edits it.
 * @param {Object[]} picked - the shapes, the first one kept.
 * @param {Object} bits - the pixels of the union.
 * @returns {Object} the mask.
 */
function mergedMask(picked, bits) {
  const [first] = picked;
  const source = first.source === "confirmed" || first.source === "accepted_batch" ? "corrected" : first.source;
  const made = { id: first.id, kind: "mask", class_id: first.class_id, source, bits, ...bitsExtent(bits) };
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
