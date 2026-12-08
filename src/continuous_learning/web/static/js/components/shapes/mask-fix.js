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
 * Create the pad of the brush.
 * @param {Object} host - what the review gives it.
 * @param {Function} host.target - gives the suggestion to paint (with `set` and `setSize`), or null.
 * @param {Function} host.image - gives the size of the image, pixels (`{width, height}`).
 * @param {Function} host.onEdit - called with the suggestion after every change of its pixels.
 * @param {Function} host.onTool - called after the tool or the size changed (the strip draws again).
 * @returns {Object} the pad: `element`, `tool`, `setTool`, `size`, `setSize`, `resize`, `undo`, `restore`,
 *   `touched`, `reduced` and `hideRing`.
 */
export function createMaskFix({ target, image, onEdit, onTool }) {
  let tool = "brush";
  let size = storedSize();
  let stroke = null;
  let frame = 0;
  const ring = el("span", { class: "brush-ring", hidden: true, "aria-hidden": "true" });
  const element = el("div", { class: "sg-paint", "aria-hidden": "true" }, ring);

  /**
   * Turn a pointer into a point of the working grid of the suggestion and of the image (relative).
   * @param {PointerEvent} event - the pointer.
   * @param {Object} item - the suggestion.
   * @returns {{grid: number[], rel: number[]}} the two points.
   */
  function pointOf(event, item) {
    const rect = element.getBoundingClientRect();
    const x = Math.min(1, Math.max(0, (event.clientX - rect.left) / rect.width));
    const y = Math.min(1, Math.max(0, (event.clientY - rect.top) / rect.height));
    return { grid: [x * item.setSize.width, y * item.setSize.height], rel: [x, y] };
  }

  /**
   * Place the ring where the pointer is, at the size of the brush.
   * @param {number[]} rel - relative `[x, y]`.
   * @param {boolean} erasing - true for the eraser look.
   */
  function placeRing(rel, erasing) {
    const full = image();
    ring.hidden = false;
    ring.style.left = `${rel[0] * 100}%`;
    ring.style.top = `${rel[1] * 100}%`;
    ring.style.width = `${(size / full.width) * 100}%`;
    ring.style.height = `${(size / full.height) * 100}%`;
    ring.style.setProperty("--c", "var(--suggest-on-canvas)");
    ring.classList.toggle("is-eraser", erasing);
  }

  /**
   * Draw the change once per frame while the pointer moves.
   * @param {Object} item - the suggestion.
   */
  function schedule(item) {
    if (frame === 0) {
      frame = requestAnimationFrame(() => {
        frame = 0;
        onEdit(item, false);
      });
    }
  }

  /**
   * Paint a segment of the stroke on the working grid.
   * @param {Object} item - the suggestion.
   * @param {number[]} from - on the grid.
   * @param {number[]} to - on the grid.
   */
  function paint(item, from, to) {
    const radius = (size * item.setSize.width) / image().width / 2;
    stampSegment(item.set, item.setSize, from, to, radius, stroke.erase ? 0 : 1);
    schedule(item);
  }

  /**
   * Keep a new size for the brush (the ring takes it at the next move; the strip is not drawn again, so a slider
   * can be dragged).
   * @param {number} next - pixels of the image.
   */
  function keepSize(next) {
    size = Math.min(SIZE_MAX, Math.max(SIZE_MIN, Math.round(next)));
    writeSetting(SIZE_KEY, String(size));
  }

  element.addEventListener("pointerdown", (event) => {
    const item = target();
    if (!item || stroke || (event.button !== 0 && event.button !== 2) || (event.pointerType === "touch" && !event.isPrimary)) {
      return;
    }
    event.stopPropagation();
    event.preventDefault();
    element.setPointerCapture(event.pointerId);
    item.history = item.history ?? [];
    item.original = item.original ?? Uint8Array.from(item.set);
    remember(item.history, item.set);
    const point = pointOf(event, item);
    stroke = { id: event.pointerId, item, last: point.grid, erase: event.button === 2 || tool === "eraser" };
    placeRing(point.rel, stroke.erase);
    paint(item, point.grid, point.grid);
  });
  element.addEventListener("pointermove", (event) => {
    const item = target();
    if (!item) {
      return;
    }
    const point = pointOf(event, item);
    placeRing(point.rel, stroke ? stroke.erase : tool === "eraser");
    if (stroke && stroke.id === event.pointerId) {
      paint(item, stroke.last, point.grid);
      stroke.last = point.grid;
    }
  });

  /**
   * End the stroke (the pointer went up or was lost).
   * @param {PointerEvent} event - the event.
   */
  function end(event) {
    if (!stroke || stroke.id !== event.pointerId) {
      return;
    }
    const { item } = stroke;
    stroke = null;
    if (frame !== 0) {
      cancelAnimationFrame(frame);
      frame = 0;
    }
    if (item.history.length > 0 && !differs(item.history.at(-1), item.set)) {
      item.history.pop();  // a stroke that changed nothing is not a step to take back
    }
    onEdit(item, true);
  }
  element.addEventListener("pointerup", end);
  element.addEventListener("pointercancel", end);
  element.addEventListener("pointerleave", () => {
    if (!stroke) {
      ring.hidden = true;
    }
  });
  element.addEventListener("contextmenu", (event) => event.preventDefault());

  return {
    element,
    tool: () => tool,
    setTool(next) {
      if (TOOLS.includes(next) && next !== tool) {
        tool = next;
        ring.classList.toggle("is-eraser", tool === "eraser");
        onTool();
      }
    },
    size: () => size,
    setSize: keepSize,
    /**
     * Make the brush larger or smaller by 15 % (50 % with Shift), at least one pixel.
     * @param {boolean} grow - true to enlarge.
     * @param {boolean} big - true for the larger step.
     */
    resize(grow, big) {
      const share = big ? 0.5 : 0.15;
      keepSize(grow ? Math.max(size + 1, size * (1 + share)) : Math.min(size - 1, size * (1 - share)));
      onTool();
    },
    /**
     * Take the last stroke of a suggestion back.
     * @param {Object} item - the suggestion.
     * @returns {boolean} true when there was a stroke to take back.
     */
    undo(item) {
      const before = item.history?.pop();
      if (!before) {
        return false;
      }
      item.set.set(before);
      onEdit(item, true);
      return true;
    },
    /**
     * Give a suggestion the pixels the model made.
     * @param {Object} item - the suggestion.
     * @returns {boolean} true when it had been changed.
     */
    restore(item) {
      if (!item.original) {
        return false;
      }
      item.set.set(item.original);
      item.history = [];
      onEdit(item, true);
      return true;
    },
    touched: (item) => Boolean(item.original) && differs(item.original, item.set),
    /**
     * Tell whether the pixels are painted on a grid smaller than the image (large images).
     * @param {Object|null} item - the suggestion.
     * @returns {boolean} true when the working grid is smaller than the image.
     */
    reduced: (item) => Boolean(item?.setSize) && item.setSize.width < image().width,
    hideRing() {
      ring.hidden = true;
    },
  };
}
