/**
 * The brush and the eraser on a suggested mask or region (issue #808, docs/UX.md 4.1). While the person corrects a
 * suggestion on the Label screen, a pad over the image takes the pointer: a drag paints (or erases) the pixels of the
 * suggestion on its own working grid, the right button erases, and a ring shows the size at the zoom now. Every stroke
 * keeps the pixels before it, so Ctrl+Z takes strokes back one by one, and the pixels of the model can be restored.
 * What the pad changes is `item.set`; the review draws it and sends it as a PNG with the answer.
 * @module components/shapes/mask-fix
 */

import { el } from "../../shell/dom.js";
import { readSetting, writeSetting } from "../../shell/store.js";
import { SIZE_DEFAULT, SIZE_MAX, SIZE_MIN, stampSegment } from "./mask-pixels.js";
import { differs, remember } from "./mask-fix-pixels.js";

const SIZE_KEY = "fix_brush_size";
const TOOLS = ["brush", "eraser"];

/**
 * Read the size kept for the brush.
 * @returns {number} pixels of the image, within the sizes of the brush.
 */
function storedSize() {
  const value = Math.round(Number(readSetting(SIZE_KEY, String(SIZE_DEFAULT))));
  return Number.isFinite(value) ? Math.min(SIZE_MAX, Math.max(SIZE_MIN, value)) : SIZE_DEFAULT;
}

/**
 * Turn a pointer into a point of the working grid of the suggestion and of the image (relative).
 * @param {Object} s - the state of the pad.
 * @param {PointerEvent} event - the pointer.
 * @param {Object} item - the suggestion.
 * @returns {{grid: number[], rel: number[]}} the two points.
 */
function pointOf(s, event, item) {
  const rect = s.element.getBoundingClientRect();
  const x = Math.min(1, Math.max(0, (event.clientX - rect.left) / rect.width));
  const y = Math.min(1, Math.max(0, (event.clientY - rect.top) / rect.height));
  return { grid: [x * item.setSize.width, y * item.setSize.height], rel: [x, y] };
}

/**
 * Place the ring where the pointer is, at the size of the brush.
 * @param {Object} s - the state of the pad.
 * @param {number[]} rel - relative `[x, y]`.
 * @param {boolean} erasing - true for the eraser look.
 */
function placeRing(s, rel, erasing) {
  const full = s.image();
  const ring = s.ring;
  ring.hidden = false;
  ring.style.left = `${rel[0] * 100}%`;
  ring.style.top = `${rel[1] * 100}%`;
  ring.style.width = `${(s.size / full.width) * 100}%`;
  ring.style.height = `${(s.size / full.height) * 100}%`;
  ring.style.setProperty("--c", "var(--suggest-on-canvas)");
  ring.classList.toggle("is-eraser", erasing);
}

/**
 * Draw the change of the frame that came.
 * @param {Object} s - the state of the pad.
 * @param {Object} item - the suggestion.
 */
function drawFrame(s, item) {
  s.frame = 0;
  s.onEdit(item, false);
}

/**
 * Draw the change once per frame while the pointer moves.
 * @param {Object} s - the state of the pad.
 * @param {Object} item - the suggestion.
 */
function schedule(s, item) {
  if (s.frame === 0) {
    s.frame = requestAnimationFrame(() => drawFrame(s, item));
  }
}

/**
 * Paint a segment of the stroke on the working grid.
 * @param {Object} s - the state of the pad.
 * @param {Object} item - the suggestion.
 * @param {number[]} from - on the grid.
 * @param {number[]} to - on the grid.
 */
function paint(s, item, from, to) {
  const radius = (s.size * item.setSize.width) / s.image().width / 2;
  stampSegment(item.set, item.setSize, from, to, radius, s.stroke.erase ? 0 : 1);
  schedule(s, item);
}

/**
 * Keep a new size for the brush (the ring takes it at the next move; the strip is not drawn again, so a slider
 * can be dragged).
 * @param {Object} s - the state of the pad.
 * @param {number} next - pixels of the image.
 */
function keepSize(s, next) {
  s.size = Math.min(SIZE_MAX, Math.max(SIZE_MIN, Math.round(next)));
  writeSetting(SIZE_KEY, String(s.size));
}

/**
 * Start a stroke: keep the pixels before it so it can be taken back, and paint its first point.
 * @param {Object} s - the state of the pad.
 * @param {PointerEvent} event - the pointer.
 */
function onDown(s, event) {
  const item = s.target();
  if (!item || s.stroke || (event.button !== 0 && event.button !== 2) || (event.pointerType === "touch" && !event.isPrimary)) {
    return;
  }
  event.stopPropagation();
  event.preventDefault();
  s.element.setPointerCapture(event.pointerId);
  item.history = item.history ?? [];
  item.original = item.original ?? Uint8Array.from(item.set);
  remember(item.history, item.set);
  const point = pointOf(s, event, item);
  s.stroke = { id: event.pointerId, item, last: point.grid, erase: event.button === 2 || s.tool === "eraser" };
  placeRing(s, point.rel, s.stroke.erase);
  paint(s, item, point.grid, point.grid);
}

/**
 * Follow the pointer with the ring, and paint while a stroke goes on.
 * @param {Object} s - the state of the pad.
 * @param {PointerEvent} event - the pointer.
 */
function onMove(s, event) {
  const item = s.target();
  if (!item) {
    return;
  }
  const point = pointOf(s, event, item);
  placeRing(s, point.rel, s.stroke ? s.stroke.erase : s.tool === "eraser");
  if (s.stroke && s.stroke.id === event.pointerId) {
    paint(s, item, s.stroke.last, point.grid);
    s.stroke.last = point.grid;
  }
}

/**
 * End the stroke (the pointer went up or was lost).
 * @param {Object} s - the state of the pad.
 * @param {PointerEvent} event - the event.
 */
function end(s, event) {
  if (!s.stroke || s.stroke.id !== event.pointerId) {
    return;
  }
  const { item } = s.stroke;
  s.stroke = null;
  if (s.frame !== 0) {
    cancelAnimationFrame(s.frame);
    s.frame = 0;
  }
  if (item.history.length > 0 && !differs(item.history.at(-1), item.set)) {
    item.history.pop();  // a stroke that changed nothing is not a step to take back
  }
  s.onEdit(item, true);
}

/**
 * Hide the ring when the pointer leaves the pad outside a stroke.
 * @param {Object} s - the state of the pad.
 */
function onLeave(s) {
  if (!s.stroke) {
    s.ring.hidden = true;
  }
}

/**
 * Choose the brush or the eraser.
 * @param {Object} s - the state of the pad.
 * @param {string} next - "brush" or "eraser".
 */
function setTool(s, next) {
  if (TOOLS.includes(next) && next !== s.tool) {
    s.tool = next;
    s.ring.classList.toggle("is-eraser", s.tool === "eraser");
    s.onTool();
  }
}

/**
 * Make the brush larger or smaller by 15 % (50 % with Shift), at least one pixel.
 * @param {Object} s - the state of the pad.
 * @param {boolean} grow - true to enlarge.
 * @param {boolean} big - true for the larger step.
 */
function resize(s, grow, big) {
  const share = big ? 0.5 : 0.15;
  const size = s.size;
  keepSize(s, grow ? Math.max(size + 1, size * (1 + share)) : Math.min(size - 1, size * (1 - share)));
  s.onTool();
}

/**
 * Take the last stroke of a suggestion back.
 * @param {Object} s - the state of the pad.
 * @param {Object} item - the suggestion.
 * @returns {boolean} true when there was a stroke to take back.
 */
function undo(s, item) {
  const before = item.history?.pop();
  if (!before) {
    return false;
  }
  item.set.set(before);
  s.onEdit(item, true);
  return true;
}

/**
 * Give a suggestion the pixels the model made.
 * @param {Object} s - the state of the pad.
 * @param {Object} item - the suggestion.
 * @returns {boolean} true when it had been changed.
 */
function restore(s, item) {
  if (!item.original) {
    return false;
  }
  item.set.set(item.original);
  item.history = [];
  s.onEdit(item, true);
  return true;
}

/**
 * Create the pad of the brush.
 * @param {Object} host - what the review gives it.
 * @param {Function} host.target - gives the suggestion to paint (with `set` and `setSize`), or null.
 * @param {Function} host.image - gives the size of the image, pixels (`{width, height}`).
 * @param {Function} host.onEdit - called with the suggestion after every change of its pixels.
 * @param {Function} host.onTool - called after the tool or the size changed (the strip draws again).
 * @returns {Object} the pad: `element`, `tool`, `setTool`, `size`, `setSize`, `resize`, `undo`, `restore`,
 *   `touched`, `reduced` and `hideRing`. `reduced(item)` tells whether the pixels are painted on a grid smaller than
 *   the image (large images).
 */
export function createMaskFix({ target, image, onEdit, onTool }) {
  const ring = el("span", { class: "brush-ring", hidden: true, "aria-hidden": "true" });
  const s = { target, image, onEdit, onTool, tool: "brush", size: storedSize(), stroke: null, frame: 0, ring, element: el("div", { class: "sg-paint", "aria-hidden": "true" }, ring) };
  s.element.addEventListener("pointerdown", (event) => onDown(s, event));
  s.element.addEventListener("pointermove", (event) => onMove(s, event));
  s.element.addEventListener("pointerup", (event) => end(s, event));
  s.element.addEventListener("pointercancel", (event) => end(s, event));
  s.element.addEventListener("pointerleave", () => onLeave(s));
  s.element.addEventListener("contextmenu", (event) => event.preventDefault());
  return {
    element: s.element,
    tool: () => s.tool,
    setTool: (next) => setTool(s, next),
    size: () => s.size,
    setSize: (next) => keepSize(s, next),
    resize: (grow, big) => resize(s, grow, big),
    undo: (item) => undo(s, item),
    restore: (item) => restore(s, item),
    touched: (item) => Boolean(item.original) && differs(item.original, item.set),
    reduced: (item) => Boolean(item?.setSize) && item.setSize.width < image().width,
    hideRing: () => (s.ring.hidden = true),
  };
}
