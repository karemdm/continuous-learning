/**
 * Filling a mask: its holes (Fill holes) and the area a closed outline holds around a point (Alt+click with the
 * brush). Pure functions on the bits of `mask-pixels.js`; they run the same in the browser and in Node.
 * @module components/shapes/mask-fill
 */

import { bitsFrom, unpack } from "./mask-pixels.js";

/**
 * Mark the unset pixels of a box that an unset path joins to a start (4 neighbours).
 * @param {Uint8Array} values - the values of the box (1 set).
 * @param {number} w - its width.
 * @param {number} h - its height.
 * @param {number[]} starts - the indexes to start from (set ones are skipped).
 * @returns {{reached: Uint8Array, edge: boolean}} the reached pixels and whether one is on the border of the box.
 */
function flood(values, w, h, starts) {
  const reached = new Uint8Array(w * h);
  const stack = [];
  let edge = false;
  for (const start of starts) {
    if (!values[start] && !reached[start]) {
      reached[start] = 1;
      stack.push(start);
    }
  }
  while (stack.length > 0) {
    const index = stack.pop();
    const x = index % w;
    const y = (index - x) / w;
    if (x === 0 || y === 0 || x === w - 1 || y === h - 1) {
      edge = true;
    }
    const around = [x > 0 ? index - 1 : -1, x < w - 1 ? index + 1 : -1, y > 0 ? index - w : -1, y < h - 1 ? index + w : -1];
    for (const next of around) {
      if (next >= 0 && !values[next] && !reached[next]) {
        reached[next] = 1;
        stack.push(next);
      }
    }
  }
  return { reached, edge };
}

/**
 * Fill the holes of a mask: every unset pixel that no unset path joins to the border of its box (Fill holes).
 * @param {Object|null} bits - the bits.
 * @returns {Object|null} new bits, or the same ones when there is no hole.
 */
export function fillHoles(bits) {
  if (!bits) {
    return bits;
  }
  const values = unpack(bits);
  const { w, h } = bits;
  const border = [];
  for (let x = 0; x < w; x += 1) {
    border.push(x, (h - 1) * w + x);
  }
  for (let y = 0; y < h; y += 1) {
    border.push(y * w, y * w + w - 1);
  }
  const { reached } = flood(values, w, h, border);
  let filled = false;
  for (let index = 0; index < values.length; index += 1) {
    if (!values[index] && !reached[index]) {
      values[index] = 1;
      filled = true;
    }
  }
  return filled ? bitsFrom(values, bits, bits.grid) : bits;
}

/**
 * Fill the area a closed outline of a mask holds around a point (Alt+click with the brush).
 * @param {Object|null} bits - the bits.
 * @param {number} px - the column of the click on the grid.
 * @param {number} py - the row of the click on the grid.
 * @returns {Object|null} new bits, or null when the point is on the mask or no closed outline is around it.
 */
export function fillInside(bits, px, py) {
  if (!bits) {
    return null;
  }
  const column = Math.floor(px) - bits.x;
  const row = Math.floor(py) - bits.y;
  if (column <= 0 || row <= 0 || column >= bits.w - 1 || row >= bits.h - 1) {
    return null;
  }
  const values = unpack(bits);
  const start = row * bits.w + column;
  if (values[start]) {
    return null;
  }
  const { reached, edge } = flood(values, bits.w, bits.h, [start]);
  if (edge) {
    return null;
  }
  for (let index = 0; index < values.length; index += 1) {
    values[index] |= reached[index];
  }
  return bitsFrom(values, bits, bits.grid);
}
