/**
 * The mask tools of the Label editor on the bits of `mask-pixels.js`: Merge joins the pixels of several shapes of a
 * class into one mask, Split cuts a mask into its separate pieces and Clean up removes the small holes and specks.
 * Pure functions, no page: they run the same in the browser and in Node.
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
 * Label the regions of the set or of the unset pixels of a box: set pixels that touch, corners included, are one
 * region (as `pieceCount` counts them), unset ones only by a side (as Fill holes floods them), so a hole never leaks
 * between two pieces that meet at a corner.
 * @param {Uint8Array} values - one byte per pixel (0 or 1).
 * @param {number} w - the width.
 * @param {number} h - the height.
 * @param {number} [value=1] - 1 for the pieces, 0 for the holes and the outside.
 * @returns {{labels: Int32Array, sizes: number[], edges: boolean[]}} the region of each pixel (from 1, 0 for the
 *   other value), the pixels of each region (`sizes[n - 1]` for region n) and whether it reaches the border of the box.
 */
function regions(values, w, h, value = 1) {
  const labels = new Int32Array(w * h);
  const sizes = [];
  const edges = [];
  const stack = [];
  for (let start = 0; start < values.length; start += 1) {
    if (values[start] !== value || labels[start] !== 0) {
      continue;
    }
    sizes.push(0);
    edges.push(false);
    labels[start] = sizes.length;
    stack.push(start);
    while (stack.length > 0) {
      const index = stack.pop();
      sizes[sizes.length - 1] += 1;
      const x = index % w;
      const y = (index - x) / w;
      edges[edges.length - 1] ||= x === 0 || y === 0 || x === w - 1 || y === h - 1;
      for (let dy = -1; dy <= 1; dy += 1) {
        for (let dx = -1; dx <= 1; dx += 1) {
          const nx = x + dx;
          const ny = y + dy;
          const next = ny * w + nx;
          const near = value === 1 || dx === 0 || dy === 0;
          if (near && nx >= 0 && ny >= 0 && nx < w && ny < h && values[next] === value && labels[next] === 0) {
            labels[next] = sizes.length;
            stack.push(next);
          }
        }
      }
    }
  }
  return { labels, sizes, edges };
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

/**
 * Remove the holes and the loose specks of a mask smaller than a size (Clean up): a speck is a piece other than the
 * largest one, which always stays; a hole is a region of unset pixels that does not reach the border of the box of the
 * mask. The specks go first, so a speck inside a hole never keeps the hole open.
 * @param {Object} bits - the bits.
 * @param {number} cells - the size, in pixels of the working grid: smaller regions go.
 * @returns {{bits: Object, holes: number, specks: number}} the new bits (the same ones when nothing goes) and how many
 *   holes were filled and specks removed.
 */
export function cleanBits(bits, cells) {
  const values = unpack(bits);
  const pieces = regions(values, bits.w, bits.h);
  const largest = pieces.sizes.reduce((best, size, at) => (size > pieces.sizes[best - 1] ? at + 1 : best), 1);
  const speck = pieces.sizes.map((size, at) => at + 1 !== largest && size < cells);
  const holes = regions(values.map((on, at) => (on && speck[pieces.labels[at] - 1] ? 0 : on)), bits.w, bits.h, 0);
  const hole = holes.sizes.map((size, at) => !holes.edges[at] && size < cells);
  const specks = speck.filter(Boolean).length;
  const filled = hole.filter(Boolean).length;
  if (specks === 0 && filled === 0) {
    return { bits, holes: 0, specks: 0 };
  }
  const kept = values.map((on, at) => Number((on === 1 && !speck[pieces.labels[at] - 1]) || hole[holes.labels[at] - 1] === true));
  return { bits: bitsFrom(kept, bits, bits.grid), holes: filled, specks };
}
