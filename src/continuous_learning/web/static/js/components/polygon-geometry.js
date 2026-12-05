/**
 * The geometry of the polygon tool (issue #225, design of issue #203 section 2): pure functions on rings of
 * vertices relative to the image (`[x, y]` from 0 to 1, origin at the top left), the same units the server keeps.
 * Distances that a person feels (the reach of a vertex, the snap radius) are measured in screen pixels, so those
 * functions take `scale`, the size of the image on screen (`{width, height}` in pixels). No DOM.
 *
 * A polygon is `{points, holes}`: the outer ring and the rings cut out of it, filled with the even-odd rule (a hole
 * is a ring inside the outer one), as on the server (`labeling/shapes.py`). The rings of a polygon are addressed by
 * number: 0 is the outer ring and `k` is the hole `k - 1`.
 * @module components/polygon-geometry
 */

/** The fewest vertices of a ring. */
export const MIN_POINTS = 3;

/**
 * Give the rings of a polygon: the outer ring first, then the holes.
 * @param {{points: number[][], holes?: number[][][]}} shape - the polygon.
 * @returns {number[][][]} the rings.
 */
export function ringsOf(shape) {
  return [shape.points, ...(shape.holes ?? [])];
}

/**
 * Give a polygon with other rings.
 * @param {Object} shape - the polygon.
 * @param {number[][][]} rings - the outer ring first, then the holes.
 * @returns {Object} a copy of the polygon with `points`, `holes` and `bbox` of these rings.
 */
export function withRings(shape, rings) {
  const [points, ...holes] = rings;
  return { ...shape, points, holes, bbox: ringBounds(points) };
}

/**
 * Give the box around a ring.
 * @param {number[][]} points - the vertices.
 * @returns {number[]} `[x, y, w, h]`, relative (all zeros for an empty ring).
 */
export function ringBounds(points) {
  if (points.length === 0) {
    return [0, 0, 0, 0];
  }
  const xs = points.map((point) => point[0]);
  const ys = points.map((point) => point[1]);
  const left = Math.min(...xs);
  const top = Math.min(...ys);
  return [left, top, Math.max(...xs) - left, Math.max(...ys) - top];
}

/**
 * Give the area of a ring (shoelace formula), whatever its direction.
 * @param {number[][]} points - the vertices.
 * @returns {number} the area, relative to the image (1 is the whole image).
 */
export function ringArea(points) {
  let sum = 0;
  for (let index = 0; index < points.length; index += 1) {
    const [x1, y1] = points[index];
    const [x2, y2] = points[(index + 1) % points.length];
    sum += x1 * y2 - x2 * y1;
  }
  return Math.abs(sum) / 2;
}

/**
 * Give the area a shape covers: a polygon without its holes, a mask by its stored share or its box.
 * @param {{kind?: string, points?: number[][], holes?: number[][][], area?: number, bbox: number[]}} shape - the shape.
 * @returns {number} the area, relative to the image.
 */
export function shapeArea(shape) {
  if (shape.kind === "mask") {
    return shape.area ?? shape.bbox[2] * shape.bbox[3];
  }
  return Math.max(0, ringArea(shape.points) - (shape.holes ?? []).reduce((sum, hole) => sum + ringArea(hole), 0));
}

/**
 * Tell whether a point is inside a ring (even-odd rule, the edge counts as inside for a horizontal ray).
 * @param {number[][]} points - the vertices.
 * @param {{x: number, y: number}} point - the point.
 * @returns {boolean} true when the point is inside.
 */
export function insideRing(points, point) {
  let inside = false;
  for (let index = 0, previous = points.length - 1; index < points.length; previous = index, index += 1) {
    const [xi, yi] = points[index];
    const [xj, yj] = points[previous];
    if ((yi > point.y) !== (yj > point.y) && point.x < ((xj - xi) * (point.y - yi)) / (yj - yi) + xi) {
      inside = !inside;
    }
  }
  return inside;
}

/**
 * Tell whether a point is on a shape: inside the outer ring of a polygon and outside its holes, or inside the box
 * of a mask (its pixels are not read here).
 * @param {Object} shape - the shape.
 * @param {{x: number, y: number}} point - the point.
 * @returns {boolean} true when a click at the point takes the shape.
 */
export function insideShape(shape, point) {
  if (shape.kind === "mask") {
    const [x, y, w, h] = shape.bbox;
    return point.x >= x && point.x <= x + w && point.y >= y && point.y <= y + h;
  }
  return insideRing(shape.points, point) && !(shape.holes ?? []).some((hole) => insideRing(hole, point));
}

/**
 * Give the shapes under a point, the smallest first (a tie keeps the order given), as `boxesUnder` does for boxes:
 * a shape inside another one can always be reached.
 * @param {Object[]} items - the shapes that can be clicked (hidden ones left out).
 * @param {{x: number, y: number}} point - the point, relative to the image.
 * @param {Function} [hit] - tells whether a shape holds the point, `(item, point)` (the pixels of a mask, issue #226);
 *   by default its outline, or the box of a mask.
 * @returns {string[]} the ids of the shapes that hold the point.
 */
export function shapesUnder(items, point, hit = insideShape) {
  return items
    .map((item, order) => ({ item, order }))
    .filter(({ item }) => hit(item, point))
    .sort((a, b) => shapeArea(a.item) - shapeArea(b.item) || a.order - b.order)
    .map(({ item }) => item.id);
}

/**
 * Give the distance in screen pixels between two relative points.
 * @param {number[]} a - a point `[x, y]`.
 * @param {number[]} b - another point.
 * @param {{width: number, height: number}} scale - the image on screen, pixels.
 * @returns {number} the distance.
 */
export function screenDistance(a, b, scale) {
  return Math.hypot((a[0] - b[0]) * scale.width, (a[1] - b[1]) * scale.height);
}

/**
 * Give the point of a segment nearest to a point, measured on screen.
 * @param {number[]} a - the start of the segment.
 * @param {number[]} b - its end.
 * @param {number[]} point - the point.
 * @param {{width: number, height: number}} scale - the image on screen, pixels.
 * @returns {{point: number[], t: number, distance: number}} the nearest point, where it is along the segment (0 at
 *   `a`, 1 at `b`) and its distance in screen pixels.
 */
export function nearestOnSegment(a, b, point, scale) {
  const ax = a[0] * scale.width;
  const ay = a[1] * scale.height;
  const dx = b[0] * scale.width - ax;
  const dy = b[1] * scale.height - ay;
  const length = dx * dx + dy * dy;
  const along = length === 0 ? 0 : Math.min(1, Math.max(0, ((point[0] * scale.width - ax) * dx + (point[1] * scale.height - ay) * dy) / length));
  const nearest = [a[0] + (b[0] - a[0]) * along, a[1] + (b[1] - a[1]) * along];
  return { point: nearest, t: along, distance: screenDistance(nearest, point, scale) };
}

/**
 * Give the vertex of a ring nearest to a point.
 * @param {number[][]} points - the vertices.
 * @param {number[]} point - the point.
 * @param {{width: number, height: number}} scale - the image on screen, pixels.
 * @returns {{index: number, distance: number}|null} the vertex and its distance in screen pixels, or null for an
 *   empty ring.
 */
export function nearestVertex(points, point, scale) {
  let best = null;
  points.forEach((vertex, index) => {
    const distance = screenDistance(vertex, point, scale);
    if (best === null || distance < best.distance) {
      best = { index, distance };
    }
  });
  return best;
}

/**
 * Give the edge of a closed ring nearest to a point.
 * @param {number[][]} points - the vertices (the last one joins the first).
 * @param {number[]} point - the point.
 * @param {{width: number, height: number}} scale - the image on screen, pixels.
 * @returns {{index: number, point: number[], t: number, distance: number}|null} the edge (from vertex `index` to
 *   the next one), its nearest point, where it is along the edge and its distance in screen pixels; null for a ring
 *   of fewer than 2 vertices.
 */
export function nearestEdge(points, point, scale) {
  if (points.length < 2) {
    return null;
  }
  let best = null;
  points.forEach((vertex, index) => {
    const found = nearestOnSegment(vertex, points[(index + 1) % points.length], point, scale);
    if (best === null || found.distance < best.distance) {
      best = { index, ...found };
    }
  });
  return best;
}

/**
 * Find where a vertex snaps: the nearest vertex of another shape within the radius and, when `edges` is on, the
 * nearest point of an edge of another shape. Vertices win over edges.
 * @param {number[]} point - where the vertex would go.
 * @param {Array<{points: number[][], holes?: number[][][]}>} shapes - the visible polygons to snap to.
 * @param {{width: number, height: number}} scale - the image on screen, pixels.
 * @param {number} radius - the reach in screen pixels.
 * @param {boolean} edges - also snap to the edges.
 * @returns {{point: number[], kind: "vertex"|"edge"}|null} the snapped point, or null when nothing is in reach.
 */
export function snapPoint(point, shapes, scale, radius, edges) {
  let vertex = null;
  let edge = null;
  for (const shape of shapes) {
    for (const ring of ringsOf(shape)) {
      const near = nearestVertex(ring, point, scale);
      if (near !== null && near.distance <= radius && (vertex === null || near.distance < vertex.distance)) {
        vertex = { point: [...ring[near.index]], distance: near.distance };
      }
      if (edges) {
        const side = nearestEdge(ring, point, scale);
        if (side !== null && side.distance <= radius && (edge === null || side.distance < edge.distance)) {
          edge = { point: side.point, distance: side.distance };
        }
      }
    }
  }
  if (vertex !== null) {
    return { point: vertex.point, kind: "vertex" };
  }
  return edge === null ? null : { point: edge.point, kind: "edge" };
}

/**
 * Keep a vertex on the image: inside `[0, 1]`, and on the border when it is within `margin` screen pixels of it.
 * @param {number[]} point - the vertex.
 * @param {{width: number, height: number}} scale - the image on screen, pixels.
 * @param {number} margin - the reach of the border, screen pixels.
 * @returns {number[]} the vertex on the image.
 */
export function clampPoint([x, y], scale, margin) {
  return [toBorder(x, scale.width, margin), toBorder(y, scale.height, margin)];
}

/**
 * Keep one coordinate on the image, and on the border when it is within `margin` screen pixels of it.
 * @param {number} value - the coordinate, relative.
 * @param {number} size - the side of the image on screen, pixels.
 * @param {number} margin - the reach of the border, screen pixels.
 * @returns {number} the coordinate in `[0, 1]`.
 */
function toBorder(value, size, margin) {
  const clamped = Math.min(1, Math.max(0, value));
  if (clamped * size <= margin) {
    return 0;
  }
  return (1 - clamped) * size <= margin ? 1 : clamped;
}

/**
 * Remove a vertex of a ring, never under three.
 * @param {number[][]} points - the vertices.
 * @param {number} index - the vertex.
 * @returns {number[][]|null} the ring without it, or null when it would have fewer than three vertices.
 */
export function withoutVertex(points, index) {
  if (points.length <= MIN_POINTS) {
    return null;
  }
  return points.filter((_, at) => at !== index);
}

/**
 * Add a vertex on an edge of a ring.
 * @param {number[][]} points - the vertices.
 * @param {number} edge - the edge, from vertex `edge` to the next one.
 * @param {number[]} point - the new vertex.
 * @returns {number[][]} the ring with the new vertex at `edge + 1`.
 */
export function withVertex(points, edge, point) {
  return [...points.slice(0, edge + 1), [...point], ...points.slice(edge + 1)];
}

/**
 * Give the middle of an edge of a ring (the keyboard way to add a vertex).
 * @param {number[][]} points - the vertices.
 * @param {number} edge - the edge, from vertex `edge` to the next one.
 * @returns {number[]} the middle point.
 */
export function edgeMiddle(points, edge) {
  const [ax, ay] = points[edge];
  const [bx, by] = points[(edge + 1) % points.length];
  return [(ax + bx) / 2, (ay + by) / 2];
}

/**
 * Move every ring of a polygon, keeping the whole shape on the image.
 * @param {number[][][]} rings - the rings.
 * @param {number} dx - the move to the right, relative.
 * @param {number} dy - the move down, relative.
 * @returns {number[][][]} the moved rings (the move is cut where the shape would leave the image).
 */
export function moveRings(rings, dx, dy) {
  const [x, y, w, h] = ringBounds(rings.flat());
  const sx = Math.min(1 - (x + w), Math.max(-x, dx));
  const sy = Math.min(1 - (y + h), Math.max(-y, dy));
  return rings.map((ring) => ring.map(([px, py]) => [px + sx, py + sy]));
}

/**
 * Move some vertices of a ring, each kept on the image.
 * @param {number[][]} points - the vertices.
 * @param {Iterable<number>} indexes - the vertices to move.
 * @param {number} dx - the move to the right, relative.
 * @param {number} dy - the move down, relative.
 * @returns {number[][]} the ring with those vertices moved.
 */
export function moveVertices(points, indexes, dx, dy) {
  const moving = new Set(indexes);
  return points.map(([x, y], index) => (moving.has(index) ? [Math.min(1, Math.max(0, x + dx)), Math.min(1, Math.max(0, y + dy))] : [x, y]));
}

/**
 * Tell whether two segments cross (touching at an end does not count).
 * @param {number[]} a - the start of the first segment.
 * @param {number[]} b - its end.
 * @param {number[]} c - the start of the second segment.
 * @param {number[]} d - its end.
 * @returns {boolean} true when they cross.
 */
export function segmentsCross(a, b, c, d) {
  const d1 = turn(c, d, a);
  const d2 = turn(c, d, b);
  const d3 = turn(a, b, c);
  const d4 = turn(a, b, d);
  return ((d1 > 0 && d2 < 0) || (d1 < 0 && d2 > 0)) && ((d3 > 0 && d4 < 0) || (d3 < 0 && d4 > 0));
}

/**
 * Give on which side of the line from `p` to `q` the point `r` lies.
 * @param {number[]} p - a point of the line.
 * @param {number[]} q - another point of the line.
 * @param {number[]} r - the point.
 * @returns {number} positive on one side, negative on the other, 0 on the line.
 */
function turn(p, q, r) {
  return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]);
}

/**
 * Tell whether a ring lies inside another one: every vertex inside and no edges crossing.
 * @param {number[][]} inner - the ring that should be inside.
 * @param {number[][]} outer - the ring around it.
 * @returns {boolean} true when `inner` is inside `outer`.
 */
export function ringInside(inner, outer) {
  if (!inner.every(([x, y]) => insideRing(outer, { x, y }))) {
    return false;
  }
  for (let i = 0; i < inner.length; i += 1) {
    for (let j = 0; j < outer.length; j += 1) {
      if (segmentsCross(inner[i], inner[(i + 1) % inner.length], outer[j], outer[(j + 1) % outer.length])) {
        return false;
      }
    }
  }
  return true;
}

/**
 * Tell whether a new hole can be cut out of a polygon: it lies inside the outer ring and apart from every hole.
 * @param {{points: number[][], holes?: number[][][]}} shape - the polygon.
 * @param {number[][]} hole - the ring to cut out.
 * @returns {boolean} true when the hole fits.
 */
export function canCut(shape, hole) {
  if (hole.length < MIN_POINTS || !ringInside(hole, shape.points)) {
    return false;
  }
  return (shape.holes ?? []).every((other) => !ringInside(hole, other) && !ringInside(other, hole) && !hole.some(([x, y]) => insideRing(other, { x, y })) && !other.some(([x, y]) => insideRing(hole, { x, y })));
}

/**
 * Write a ring as an SVG path in pixels of the image.
 * @param {number[][]} points - the vertices.
 * @param {{width: number, height: number}} size - the image, pixels.
 * @param {boolean} [closed=true] - join the last vertex to the first.
 * @returns {string} the path data, for example `M10 20L30 40Z`.
 */
export function ringPath(points, size, closed = true) {
  if (points.length === 0) {
    return "";
  }
  const parts = points.map(([x, y], index) => `${index === 0 ? "M" : "L"}${round(x * size.width)} ${round(y * size.height)}`);
  return parts.join("") + (closed ? "Z" : "");
}

/**
 * Round a pixel value for a path (two decimals are below what a screen shows).
 * @param {number} value - the value.
 * @returns {number} the rounded value.
 */
function round(value) {
  return Math.round(value * 100) / 100;
}
