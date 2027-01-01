/**
 * The mask tools of the Label editor on the bits of `mask-pixels.js`: Merge joins the pixels of several shapes of a
 * class into one mask, Split cuts a mask into its separate pieces. Pure functions, no page: they run the same in the
 * browser and in Node.
 * @module components/shapes/mask-tools
 */

import { bitsFrom, combine, unpack } from "./mask-pixels.js";

/**
 * Join the pixels of several masks of the same grid into one (Merge).
 * @param {Object[]} list - the bits of each shape; none is null.
 * @returns {Object|null} the bits of the union, or null for an empty list.
 */
export function mergeBits(list) {
  return list.reduce((joined, bits) => combine(joined, bits, "union"), null);
}

/**
 * Label the regions of some values, the pixels that touch (corners included) in one region, as `pieceCount` counts
 * them.
 * @param {Uint8Array} values - one byte per pixel (0 or 1).
 * @param {number} w - the width.
 * @param {number} h - the height.
 * @returns {{labels: Int32Array, sizes: number[]}} the region of each pixel (from 1, 0 where unset) and the pixels of
 *   each region (`sizes[n - 1]` for region n).
 */
function regions(values, w, h) {
  const labels = new Int32Array(w * h);
  const sizes = [];
  const stack = [];
  for (let start = 0; start < values.length; start += 1) {
    if (values[start] !== 1 || labels[start] !== 0) {
      continue;
    }
    sizes.push(0);
    labels[start] = sizes.length;
    stack.push(start);
    while (stack.length > 0) {
      const index = stack.pop();
      sizes[sizes.length - 1] += 1;
      const x = index % w;
      const y = (index - x) / w;
      for (let dy = -1; dy <= 1; dy += 1) {
        for (let dx = -1; dx <= 1; dx += 1) {
          const nx = x + dx;
          const ny = y + dy;
          const next = ny * w + nx;
          if (nx >= 0 && ny >= 0 && nx < w && ny < h && values[next] === 1 && labels[next] === 0) {
            labels[next] = sizes.length;
            stack.push(next);
          }
        }
      }
    }
  }
  return { labels, sizes };
}

/**
 * Cut a mask into its separate pieces (Split), the largest first.
 * @param {Object} bits - the bits.
 * @returns {Object[]} the bits of each piece; one piece gives the same bits back.
 */
export function splitBits(bits) {
  const { labels, sizes } = regions(unpack(bits), bits.w, bits.h);
  if (sizes.length < 2) {
    return [bits];
  }
  const order = sizes.map((size, at) => [size, at + 1]).sort((a, b) => b[0] - a[0]);
  return order.map(([, region]) => bitsFrom(labels.map((label) => (label === region ? 1 : 0)), bits, bits.grid));
}
