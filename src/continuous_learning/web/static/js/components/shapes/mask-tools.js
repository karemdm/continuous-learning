/**
 * The mask tools of the Label editor on the bits of `mask-pixels.js`: Merge joins the pixels of several shapes of a
 * class into one mask. Pure functions, no page: they run the same in the browser and in Node.
 * @module components/shapes/mask-tools
 */

import { combine } from "./mask-pixels.js";

/**
 * Join the pixels of several masks of the same grid into one (Merge).
 * @param {Object[]} list - the bits of each shape; none is null.
 * @returns {Object|null} the bits of the union, or null for an empty list.
 */
export function mergeBits(list) {
  return list.reduce((joined, bits) => combine(joined, bits, "union"), null);
}
