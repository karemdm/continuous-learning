/**
 * The geometry of the similarity map, all pure: how a point of the map (the box -1 to 1) lands on the canvas and back,
 * which points are inside a drawn shape, the hull of some points, the clusters of a map with their outlines and a
 * simplified outline.
 * @module components/curation/map-geometry
 */

const WORLD = 2.2;  // the box of the map plus a margin, in map units
export const MAX_ZOOM = 40;
export const MIN_ZOOM = 0.5;
const FIT_MARGIN = 0.06;  // the share of the canvas left free on each side of the points when the map fits them
const MIN_SPAN = 0.2;  // map units: a map of one point or a line of points is not zoomed in without end
const LASSO_POINTS = 24;  // the most points a saved lasso keeps
const SHAPES = new WeakMap();  // the clusters of each map read, worked out once (a new read is a new object)

/**
 * Make the view of a map that shows everything.
 * @returns {{zoom: number, x: number, y: number}} zoom 1 and no pan.
 */
export function homeView() {
  return { zoom: 1, x: 0, y: 0 };
}

/**
 * Make the view that shows every point of a map as large as the canvas allows, with a margin: the layout of a
 * small or uneven dataset can fill only part of the box of the map, which would leave most of the canvas empty.
 * @param {{x?: number[], y?: number[]}|null} data - the map read (its points in map units).
 * @param {{width: number, height: number}} size - the canvas size.
 * @returns {{zoom: number, x: number, y: number}} the view; the home view when there are no points.
 */
export function fittedView(data, size) {
  const xs = data?.x ?? [];
  const ys = data?.y ?? [];
  if (xs.length === 0 || size.width <= 0 || size.height <= 0) {
    return homeView();
  }
  const [left, right, bottom, top] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
  const scale = baseScale(size);
  const room = 1 - FIT_MARGIN * 2;
  const wide = (size.width * room) / (Math.max(right - left, MIN_SPAN) * scale);
  const tall = (size.height * room) / (Math.max(top - bottom, MIN_SPAN) * scale);
  const zoom = Math.min(MAX_ZOOM, Math.max(MIN_ZOOM, Math.min(wide, tall)));
  return { zoom, x: -(left + right) / 2, y: -(bottom + top) / 2 };
}

/**
 * Give how many canvas pixels one map unit takes at zoom 1.
 * @param {{width: number, height: number}} size - the canvas size in pixels.
 * @returns {number} the pixels per unit.
 */
export function baseScale(size) {
  return Math.min(size.width, size.height) / WORLD;
}

/**
 * Turn a point of the map into a point of the canvas.
 * @param {{zoom: number, x: number, y: number}} view - the pan and zoom.
 * @param {{width: number, height: number}} size - the canvas size.
 * @param {number} x - map x.
 * @param {number} y - map y (up is positive, so it is flipped).
 * @returns {[number, number]} the canvas x and y.
 */
export function toScreen(view, size, x, y) {
  const scale = baseScale(size) * view.zoom;
  return [size.width / 2 + (x + view.x) * scale, size.height / 2 - (y + view.y) * scale];
}

/**
 * Turn a point of the canvas into a point of the map.
 * @param {{zoom: number, x: number, y: number}} view - the pan and zoom.
 * @param {{width: number, height: number}} size - the canvas size.
 * @param {number} px - canvas x.
 * @param {number} py - canvas y.
 * @returns {[number, number]} the map x and y.
 */
export function toWorld(view, size, px, py) {
  const scale = baseScale(size) * view.zoom;
  return [(px - size.width / 2) / scale - view.x, -(py - size.height / 2) / scale - view.y];
}

/**
 * Zoom around a point of the canvas, so the map point under the pointer stays under it.
 * @param {{zoom: number, x: number, y: number}} view - the current view.
 * @param {{width: number, height: number}} size - the canvas size.
 * @param {number} px - canvas x of the pointer.
 * @param {number} py - canvas y of the pointer.
 * @param {number} factor - how much to multiply the zoom by.
 * @returns {{zoom: number, x: number, y: number}} the new view.
 */
export function zoomAt(view, size, px, py, factor) {
  const zoom = Math.max(MIN_ZOOM, Math.min(MAX_ZOOM, view.zoom * factor));
  const [wx, wy] = toWorld(view, size, px, py);
  const scale = baseScale(size) * zoom;
  return { zoom, x: (px - size.width / 2) / scale - wx, y: -(py - size.height / 2) / scale - wy };
}

/**
 * Tell whether a point is inside a polygon (even-odd rule).
 * @param {number} x - the point x.
 * @param {number} y - the point y.
 * @param {Array<[number, number]>} polygon - the corners.
 * @returns {boolean} true when inside.
 */
export function pointInPolygon(x, y, polygon) {
  let inside = false;
  for (let i = 0, j = polygon.length - 1; i < polygon.length; j = i, i += 1) {
    const [xi, yi] = polygon[i];
    const [xj, yj] = polygon[j];
    if (yi > y !== yj > y && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) {
      inside = !inside;
    }
  }
  return inside;
}

/**
 * Turn two opposite corners into the four corners of a box.
 * @param {[number, number]} a - one corner.
 * @param {[number, number]} b - the opposite corner.
 * @returns {Array<[number, number]>} the corners in order.
 */
export function boxPolygon(a, b) {
  return [a, [b[0], a[1]], b, [a[0], b[1]]];
}

/**
 * List the points inside a shape.
 * @param {number[]} xs - the x of each point.
 * @param {number[]} ys - the y of each point.
 * @param {Array<[number, number]>} polygon - the shape.
 * @returns {number[]} the indexes of the points inside.
 */
export function pointsInside(xs, ys, polygon) {
  if (polygon.length < 3) {
    return [];
  }
  const inside = [];
  for (let i = 0; i < xs.length; i += 1) {
    if (pointInPolygon(xs[i], ys[i], polygon)) {
      inside.push(i);
    }
  }
  return inside;
}

/**
 * Give the cross product of two turns (positive for a left turn).
 * @param {[number, number]} o - the corner.
 * @param {[number, number]} a - the first point.
 * @param {[number, number]} b - the second point.
 * @returns {number} the cross product.
 */
function cross(o, a, b) {
  return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
}

/**
 * Build one half of a hull.
 * @param {Array<[number, number]>} list - points sorted along one direction.
 * @returns {Array<[number, number]>} the chain without its last point.
 */
function halfHull(list) {
  const chain = [];
  for (const point of list) {
    while (chain.length >= 2 && cross(chain[chain.length - 2], chain[chain.length - 1], point) <= 0) {
      chain.pop();
    }
    chain.push(point);
  }
  chain.pop();
  return chain;
}

/**
 * Compute the convex hull of some points (Andrew's monotone chain).
 * @param {Array<[number, number]>} points - the points.
 * @returns {Array<[number, number]>} the hull, counter-clockwise; the points themselves when there are fewer than 3.
 */
export function convexHull(points) {
  const sorted = [...points].sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  if (sorted.length < 3) {
    return sorted;
  }
  return [...halfHull(sorted), ...halfHull([...sorted].reverse())];
}

/**
 * Group the points of a map by cluster, with the outline of each. The work is done once per map read: drawing and
 * clicking use the same groups until the map is read again.
 * @param {{cluster: number[], x: number[], y: number[]}} data - the map.
 * @returns {Map<number, {points: Array<[number, number]>, hull: Array<[number, number]>}>} the points of each
 *   cluster and its convex hull, in map units (the hull of fewer than 3 points is the points themselves).
 */
export function clusterShapes(data) {
  if (!SHAPES.has(data)) {
    const groups = new Map();
    data.cluster.forEach((number, index) => {
      if (!groups.has(number)) {
        groups.set(number, []);
      }
      groups.get(number).push([data.x[index], data.y[index]]);
    });
    const shapes = new Map([...groups].map(([number, points]) => [number, { points, hull: convexHull(points) }]));
    SHAPES.set(data, shapes);
  }
  return SHAPES.get(data);
}

/**
 * Keep at most `limit` points of an outline, evenly spaced along it (a drawn lasso has hundreds).
 * @param {Array<[number, number]>} points - the outline.
 * @param {number} [limit] - the most points to keep.
 * @returns {Array<[number, number]>} the simplified outline.
 */
export function simplify(points, limit = LASSO_POINTS) {
  if (points.length <= limit) {
    return points;
  }
  return Array.from({ length: limit }, (_, index) => points[Math.floor((index * points.length) / limit)]);
}

/**
 * Give the centre of some points.
 * @param {Array<[number, number]>} points - the points.
 * @returns {[number, number]} the mean x and y.
 */
export function centre(points) {
  const sum = points.reduce((total, point) => [total[0] + point[0], total[1] + point[1]], [0, 0]);
  return [sum[0] / Math.max(1, points.length), sum[1] / Math.max(1, points.length)];
}
