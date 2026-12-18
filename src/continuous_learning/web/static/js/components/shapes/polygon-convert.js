/**
 * Polygon to mask and the simplification of an outline traced from a mask. The functions are
 * pure: they work on relative rings (`[x, y]` between 0 and 1 of the image), as `labeling/shapes/geometry.py` does on the
 * server, with the same rules (pixel centres and the even-odd rule for the pixels, Douglas-Peucker for the vertices).
 * @module components/shapes/polygon-convert
 */

import { ringBounds } from "./polygon-geometry.js";
import { bitsFrom } from "./mask-pixels.js";

/** The tolerance of the slider of a traced polygon that does not carry its own, in pixels. */
export const TOLERANCE_DEFAULT = 0.5;
/** The largest tolerance of the slider, in pixels (`TOLERANCE_MAX` on the server). */
export const TOLERANCE_MAX = 20;
/** The step of the slider, in pixels. */
export const TOLERANCE_STEP = 0.5;
/** Below this tolerance, in pixels, an outline whose simplified rings keep crossing is kept as traced. */
const TOLERANCE_FLOOR = 0.5;
/** A ring keeps at least this many vertices. */
const RING_MIN = 3;

/**
 * Give the distance of a point from the line through two others.
 * @param {number[]} point - the point, `[x, y]`.
 * @param {number[]} from - the start of the line.
 * @param {number[]} to - the end of the line.
 * @returns {number} the distance (to the start when the two ends are the same point).
 */
function lineGap(point, from, to) {
  const dx = to[0] - from[0];
  const dy = to[1] - from[1];
  const length = Math.hypot(dx, dy);
  if (length === 0) {
    return Math.hypot(point[0] - from[0], point[1] - from[1]);
  }
  return Math.abs(dx * (point[1] - from[1]) - dy * (point[0] - from[0])) / length;
}

/**
 * Remove the vertices of a closed ring that are closer than a tolerance to the outline (Douglas-Peucker).
 * @param {number[][]} ring - the vertices in pixels.
 * @param {number} tolerance - the largest distance a removed vertex may have, in pixels; 0 or less keeps the ring.
 * @returns {number[][]} the simplified ring; the ring itself when fewer than three vertices would be left.
 */
export function simplifyRing(ring, tolerance) {
  if (tolerance <= 0 || ring.length <= RING_MIN + 1) {
    return ring;
  }
  let far = 0;
  let farthest = -1;
  ring.forEach((point, index) => {
    const away = Math.hypot(point[0] - ring[0][0], point[1] - ring[0][1]);
    if (away > farthest) {
      farthest = away;
      far = index;
    }
  });
  const closed = [...ring, ring[0]];
  const keep = new Array(closed.length).fill(false);
  keep[0] = true;
  keep[far] = true;
  keep[closed.length - 1] = true;
  const stack = [[0, far], [far, closed.length - 1]];
  while (stack.length > 0) {
    const [low, high] = stack.pop();
    let worst = -1;
    let worstGap = -1;
    for (let index = low + 1; index < high; index += 1) {
      const gap = lineGap(closed[index], closed[low], closed[high]);
      if (gap > worstGap) {
        worstGap = gap;
        worst = index;
      }
    }
    if (worst >= 0 && worstGap > tolerance) {
      keep[worst] = true;
      stack.push([low, worst], [worst, high]);
    }
  }
  const kept = ring.filter((_, index) => keep[index]);
  return kept.length < RING_MIN ? ring : kept;
}

/**
 * Give the side a point is on of the line through two others (the cross product).
 * @param {number[]} from - the start of the line.
 * @param {number[]} to - the end of the line.
 * @param {number[]} point - the point.
 * @returns {number} positive on one side, negative on the other, 0 on the line.
 */
function side(from, to, point) {
  return (to[0] - from[0]) * (point[1] - from[1]) - (to[1] - from[1]) * (point[0] - from[0]);
}

/**
 * Tell whether a point on the line of a segment lies within its ends.
 * @param {number[]} from - the start of the segment.
 * @param {number[]} to - the end of the segment.
 * @param {number[]} point - the point.
 * @returns {boolean} true inside the bounding box of the segment.
 */
function within(from, to, point) {
  return Math.min(from[0], to[0]) <= point[0] && point[0] <= Math.max(from[0], to[0])
    && Math.min(from[1], to[1]) <= point[1] && point[1] <= Math.max(from[1], to[1]);
}

/**
 * Tell whether two segments cut or touch each other (`labeling/shapes/crossing.py` on the server).
 * @param {number[][]} first - the two ends of the first segment.
 * @param {number[][]} second - the two ends of the second segment.
 * @returns {boolean} true when they cross, or when an end of one lies on the other.
 */
function segmentsMeet([a, b], [c, d]) {
  const d1 = side(c, d, a);
  const d2 = side(c, d, b);
  const d3 = side(a, b, c);
  const d4 = side(a, b, d);
  if (d1 * d2 < 0 && d3 * d4 < 0) {
    return true;
  }
  return (d1 === 0 && within(c, d, a)) || (d2 === 0 && within(c, d, b))
    || (d3 === 0 && within(a, b, c)) || (d4 === 0 && within(a, b, d));
}

/**
 * Tell whether the rings of a polygon cross: a ring itself, or a hole and the outline (edges that follow each
 * other in a ring share a vertex and do not count).
 * @param {number[][][]} rings - the outer ring and its holes, in any unit.
 * @returns {boolean} true when an edge cuts or touches another edge it does not follow.
 */
export function ringsCross(rings) {
  const edges = rings.flatMap((ring, number) => ring.map((point, index) => ({
    ends: [point, ring[(index + 1) % ring.length]], number, index, count: ring.length,
  })));
  for (let first = 0; first < edges.length; first += 1) {
    for (let second = first + 1; second < edges.length; second += 1) {
      const one = edges[first];
      const other = edges[second];
      const gap = other.index - one.index;
      if (one.number === other.number && (gap === 1 || gap === one.count - 1)) {
        continue;
      }
      if (segmentsMeet(one.ends, other.ends)) {
        return true;
      }
    }
  }
  return false;
}

/**
 * Simplify the outline of a polygon that came from a mask, halving the tolerance while the rings would cross.
 * @param {number[][][]} rings - the outline: the outer ring first, then the holes, relative.
 * @param {number} tolerance - the tolerance in pixels of the image.
 * @param {{width: number, height: number}} size - the image in pixels.
 * @returns {number[][][]} the rings, relative; a hole that would collapse keeps its outline, and the outline as
 * it is when the rings cross down to half a pixel.
 */
export function simplifyOutline(rings, tolerance, size) {
  const pixels = rings.map((ring) => ring.map(([x, y]) => [x * size.width, y * size.height]));
  for (let value = tolerance; value >= TOLERANCE_FLOOR; value /= 2) {
    const simplified = pixels.map((ring) => simplifyRing(ring, value));
    if (!ringsCross(simplified)) {
      return simplified.map((ring) => ring.map(([x, y]) => [x / size.width, y / size.height]));
    }
  }
  return rings;
}

/**
 * Give the rows of a ring that a scanline at height `y` crosses, as the x of each crossing.
 * @param {number[][]} ring - the vertices in pixels of the grid.
 * @param {number} y - the height of the scanline.
 * @returns {number[]} the x of every edge that crosses it.
 */
function crossings(ring, y) {
  const found = [];
  for (let index = 0; index < ring.length; index += 1) {
    const [x0, y0] = ring[index];
    const [x1, y1] = ring[(index + 1) % ring.length];
    if ((y0 <= y && y < y1) || (y1 <= y && y < y0)) {
      found.push(x0 + ((y - y0) / (y1 - y0)) * (x1 - x0));
    }
  }
  return found;
}

/**
 * Turn a polygon into the pixels of a mask on the working grid: a pixel is set when its centre is inside the outer
 * ring and not inside a hole (the even-odd rule over every ring).
 * @param {{points: number[][], holes?: number[][][]}} shape - the polygon, relative.
 * @param {Object} grid - the working grid (`workSize`): `{width, height}` in pixels.
 * @returns {Object|null} the bits (`mask-pixels.js`), or null when no pixel centre is inside.
 */
export function polygonBits(shape, grid) {
  const [x, y, w, h] = ringBounds(shape.points);
  const left = Math.max(0, Math.floor(x * grid.width));
  const top = Math.max(0, Math.floor(y * grid.height));
  const right = Math.min(grid.width, Math.ceil((x + w) * grid.width));
  const bottom = Math.min(grid.height, Math.ceil((y + h) * grid.height));
  const part = { x: left, y: top, w: Math.max(0, right - left), h: Math.max(0, bottom - top) };
  if (part.w === 0 || part.h === 0) {
    return null;
  }
  const rings = [shape.points, ...(shape.holes ?? [])].map((ring) => ring.map(([px, py]) => [px * grid.width, py * grid.height]));
  const values = new Uint8Array(part.w * part.h);
  for (let row = 0; row < part.h; row += 1) {
    const found = rings.flatMap((ring) => crossings(ring, top + row + 0.5)).sort((a, b) => a - b);
    for (let pair = 0; pair + 1 < found.length; pair += 2) {
      const from = Math.max(left, Math.ceil(found[pair] - 0.5));
      const to = Math.min(right, Math.ceil(found[pair + 1] - 0.5));
      for (let column = from; column < to; column += 1) {
        values[row * part.w + (column - left)] = 1;
      }
    }
  }
  return bitsFrom(values, part, grid);
}
