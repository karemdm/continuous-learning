/**
 * The pointer tools of the map: click (a point or a cluster), box, lasso, pan, the wheel to zoom, a double click to
 * come back, and the handles of a region being reshaped. The tools only report what the person did through the
 * hooks of the map (`onPick`, `onDraft`, `onHover`, `onEdit`); the map decides what it means.
 * @module components/curation/map-tools
 */

import { boxPolygon, convexHull, homeView, pointInPolygon, pointsInside, simplify, toScreen, toWorld, zoomAt } from "./map-geometry.js";

const HIT_PX = 9;  // how near a click must be to a point
const DRAG_PX = 4;  // a gesture shorter than this is a click
const LASSO_MIN = 3;  // a lasso with fewer points than this is a click
const WHEEL_STEP = 1.15;
const HANDLE_PX = 9;

/**
 * Give the position of a pointer event on the canvas.
 * @param {HTMLCanvasElement} canvas - the canvas.
 * @param {PointerEvent|WheelEvent|MouseEvent} event - the event.
 * @returns {[number, number]} x and y in canvas pixels.
 */
function canvasPoint(canvas, event) {
  const box = canvas.getBoundingClientRect();
  return [event.clientX - box.left, event.clientY - box.top];
}

/**
 * Find the point nearest to a canvas position, when it is close enough.
 * @param {Object} m - the map state.
 * @param {number} px - canvas x.
 * @param {number} py - canvas y.
 * @returns {number} the index of the point, or -1.
 */
export function nearestPoint(m, px, py) {
  let best = -1;
  let bestDistance = HIT_PX * HIT_PX;
  for (let i = 0; i < m.data.ids.length; i += 1) {
    const [x, y] = toScreen(m.view, m.size, m.data.x[i], m.data.y[i]);
    const distance = (x - px) ** 2 + (y - py) ** 2;
    if (distance < bestDistance) {
      best = i;
      bestDistance = distance;
    }
  }
  return best;
}

/**
 * Find the cluster whose outline holds a map position.
 * @param {Object} m - the map state.
 * @param {number} wx - map x.
 * @param {number} wy - map y.
 * @returns {number} the cluster number, or -1.
 */
function clusterAt(m, wx, wy) {
  const byCluster = new Map();
  m.data.cluster.forEach((number, index) => {
    byCluster.set(number, [...(byCluster.get(number) ?? []), [m.data.x[index], m.data.y[index]]]);
  });
  for (const [number, points] of byCluster) {
    if (points.length >= 3 && pointInPolygon(wx, wy, convexHull(points))) {
      return number;
    }
  }
  return -1;
}

/**
 * Handle a click: the point under it, else the cluster under it, else nothing.
 * @param {Object} m - the map state.
 * @param {number} px - canvas x.
 * @param {number} py - canvas y.
 * @param {boolean} additive - whether Shift was held.
 */
function clickAt(m, px, py, additive) {
  const near = nearestPoint(m, px, py);
  if (near >= 0) {
    m.hooks.onPick([near], additive);
    return;
  }
  const [wx, wy] = toWorld(m.view, m.size, px, py);
  const cluster = clusterAt(m, wx, wy);
  const inside = cluster < 0 ? [] : m.data.cluster.flatMap((number, index) => (number === cluster ? [index] : []));
  m.hooks.onPick(inside, additive, cluster);
}

/**
 * Find the handle of the region being edited that is under a canvas position.
 * @param {Object} m - the map state.
 * @param {number} px - canvas x.
 * @param {number} py - canvas y.
 * @returns {number} the index of the handle, or -1.
 */
function handleAt(m, px, py) {
  const polygon = m.editing?.polygon ?? [];
  return polygon.findIndex(([x, y]) => {
    const [sx, sy] = toScreen(m.view, m.size, x, y);
    return Math.abs(sx - px) <= HANDLE_PX && Math.abs(sy - py) <= HANDLE_PX;
  });
}

/**
 * Start a gesture for the tool in use.
 * @param {Object} m - the map state.
 * @param {number} px - canvas x.
 * @param {number} py - canvas y.
 * @returns {Object|null} the gesture, or null when the tool has none (click acts on release).
 */
function startGesture(m, px, py) {
  const world = toWorld(m.view, m.size, px, py);
  const handle = m.editing ? handleAt(m, px, py) : -1;
  if (handle >= 0) {
    return { kind: "handle", index: handle, start: [px, py] };
  }
  if (m.tool === "box") {
    return { kind: "box", from: world, start: [px, py] };
  }
  if (m.tool === "lasso") {
    return { kind: "lasso", path: [world], start: [px, py] };
  }
  return { kind: m.tool === "pan" ? "pan" : "click", last: [px, py], start: [px, py] };
}

/**
 * Move a gesture to a new pointer position.
 * @param {Object} m - the map state.
 * @param {Object} gesture - the gesture.
 * @param {number} px - canvas x.
 * @param {number} py - canvas y.
 */
function moveGesture(m, gesture, px, py) {
  const world = toWorld(m.view, m.size, px, py);
  if (gesture.kind === "box") {
    m.draft = { kind: "box", polygon: boxPolygon(gesture.from, world), corners: [gesture.from, world] };
  } else if (gesture.kind === "lasso") {
    gesture.path.push(world);
    m.draft = { kind: "lasso", polygon: [...gesture.path] };
  } else if (gesture.kind === "pan") {
    const scale = Math.min(m.size.width, m.size.height) / 2.2 * m.view.zoom;
    m.view = { ...m.view, x: m.view.x + (px - gesture.last[0]) / scale, y: m.view.y - (py - gesture.last[1]) / scale };
    gesture.last = [px, py];
  } else if (gesture.kind === "handle") {
    m.hooks.onEdit(gesture.index, world);
  }
  m.hooks.repaint();
}

/**
 * Finish a gesture: a drawn shape becomes a draft with the points inside it.
 * @param {Object} m - the map state.
 * @param {Object} gesture - the gesture.
 * @param {number} px - canvas x.
 * @param {number} py - canvas y.
 * @param {boolean} additive - whether Shift was held.
 */
function endGesture(m, gesture, px, py, additive) {
  const drawn = gesture.kind === "lasso" ? gesture.path.length > LASSO_MIN : false;  // a closed lasso ends where it began
  const moved = drawn || Math.hypot(px - gesture.start[0], py - gesture.start[1]) >= DRAG_PX;
  if (gesture.kind === "click" || !moved) {
    m.draft = null;
    m.hooks.repaint();
    if (gesture.kind !== "pan") {
      clickAt(m, px, py, additive);
    }
    return;
  }
  if (gesture.kind === "lasso" && gesture.path.length < LASSO_MIN) {  // too short to hold anything: nothing is drawn
    m.draft = null;
    m.hooks.repaint();
    return;
  }
  if (gesture.kind === "box" || gesture.kind === "lasso") {
    const polygon = m.draft.polygon;
    const inside = pointsInside(m.data.x, m.data.y, polygon);
    const points = gesture.kind === "box" ? m.draft.corners : simplify(polygon);
    m.draft = { kind: gesture.kind, polygon: gesture.kind === "box" ? polygon : points, points };
    m.hooks.onDraft(inside, additive);
  }
}

/**
 * Wire the pointer, wheel and double-click tools on a canvas.
 * @param {Object} m - the map state (it carries `hooks`, `view`, `size`, `data`, `tool`, `draft`, `editing`).
 * @param {HTMLCanvasElement} canvas - the canvas.
 * @param {AbortSignal} signal - aborting it removes the listeners.
 */
export function wireTools(m, canvas, signal) {
  const options = { signal };
  canvas.addEventListener("pointerdown", (event) => {
    if (m.data === null || event.button !== 0) {
      return;
    }
    canvas.setPointerCapture(event.pointerId);
    const [px, py] = canvasPoint(canvas, event);
    m.gesture = startGesture(m, px, py);
    if (m.gesture.kind === "lasso" || m.gesture.kind === "box") {
      m.draft = null;
    }
  }, options);
  canvas.addEventListener("pointermove", (event) => {
    const [px, py] = canvasPoint(canvas, event);
    if (m.gesture) {
      moveGesture(m, m.gesture, px, py);
    } else if (m.data !== null) {
      m.hooks.onHover(nearestPoint(m, px, py), px, py);
    }
  }, options);
  canvas.addEventListener("pointerup", (event) => {
    if (!m.gesture) {
      return;
    }
    const [px, py] = canvasPoint(canvas, event);
    const gesture = m.gesture;
    m.gesture = null;
    endGesture(m, gesture, px, py, event.shiftKey);
    m.hooks.repaint();
  }, options);
  canvas.addEventListener("pointercancel", () => {
    m.gesture = null;
  }, options);
  canvas.addEventListener("wheel", (event) => {
    event.preventDefault();
    const [px, py] = canvasPoint(canvas, event);
    m.view = zoomAt(m.view, m.size, px, py, event.deltaY < 0 ? WHEEL_STEP : 1 / WHEEL_STEP);
    m.hooks.repaint();
  }, { signal, passive: false });
  canvas.addEventListener("dblclick", () => {
    m.view = homeView();
    m.hooks.repaint();
  }, options);
}
