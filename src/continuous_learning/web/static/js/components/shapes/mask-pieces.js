/**
 * The pieces of a mask: whether a stroke touches a mask, and how many separate regions a mask has.
 * Pure functions, no page: they run the same in the browser and in Node.
 * @module components/shapes/mask-pieces
 */

import { bitsHas, unpack } from "./mask-pixels.js";

/** The pieces of each bits, counted once (bits never change). */
const counted = new WeakMap();

/**
 * Tell whether two masks of the same grid overlap or touch (a pixel of one is next to a pixel of the other, corners
 * included).
 * @param {Object|null} a - the first bits.
 * @param {Object|null} b - the second bits.
 * @returns {boolean} true when they overlap or touch.
 */
export function bitsTouch(a, b) {
  if (!a || !b) {
    return false;
  }
  const left = Math.max(a.x - 1, b.x);
  const right = Math.min(a.x + a.w + 1, b.x + b.w);
  const top = Math.max(a.y - 1, b.y);
  const bottom = Math.min(a.y + a.h + 1, b.y + b.h);
  if (left >= right || top >= bottom) {
    return false;
  }
  const own = unpack(b);
  for (let y = top; y < bottom; y += 1) {
    for (let x = left; x < right; x += 1) {
      if (own[(y - b.y) * b.w + (x - b.x)] && nearSet(a, x, y)) {
        return true;
      }
    }
  }
  return false;
}

/**
 * Tell whether a pixel of a mask is set at a point of the grid or next to it.
 * @param {Object} bits - the bits.
 * @param {number} x - the column on the grid.
 * @param {number} y - the row on the grid.
 * @returns {boolean} true when one of the nine pixels is set.
 */
function nearSet(bits, x, y) {
  for (let dy = -1; dy <= 1; dy += 1) {
    for (let dx = -1; dx <= 1; dx += 1) {
      if (bitsHas(bits, x + dx, y + dy)) {
        return true;
      }
    }
  }
  return false;
}

/**
 * Count the separate regions of a mask (pixels that touch, corners included, are one region).
 * @param {Object|null} bits - the bits.
 * @returns {number} the number of regions, 0 for no bits.
 */
export function pieceCount(bits) {
  if (!bits) {
    return 0;
  }
  if (!counted.has(bits)) {
    counted.set(bits, countRegions(unpack(bits), bits.w, bits.h));
  }
  return counted.get(bits);
}

/**
 * Count the regions of some values by flooding each one from its first pixel.
 * @param {Uint8Array} values - one byte per pixel (0 or 1), changed in place.
 * @param {number} w - the width.
 * @param {number} h - the height.
 * @returns {number} the number of regions.
 */
function countRegions(values, w, h) {
  let regions = 0;
  const stack = [];
  for (let start = 0; start < values.length; start += 1) {
    if (values[start] !== 1) {
      continue;
    }
    regions += 1;
    values[start] = 0;
    stack.push(start);
    while (stack.length > 0) {
      const index = stack.pop();
      const x = index % w;
      const y = (index - x) / w;
      for (let dy = -1; dy <= 1; dy += 1) {
        for (let dx = -1; dx <= 1; dx += 1) {
          const nx = x + dx;
          const ny = y + dy;
          const next = ny * w + nx;
          if (nx >= 0 && ny >= 0 && nx < w && ny < h && values[next] === 1) {
            values[next] = 0;
            stack.push(next);
          }
        }
      }
    }
  }
  return regions;
}
