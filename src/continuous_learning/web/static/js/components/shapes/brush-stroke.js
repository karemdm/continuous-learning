/**
 * The strokes of the brush: where they begin, grow and end, and how the pixels of the masks change.
 * @module components/shapes/brush-stroke
 */

import { OFFSET_PX } from "./brush-config.js";
import { brushTarget, onGrid, valuesOfMasks } from "./brush-ring.js";
import { fillHoles, fillInside } from "./mask-fill.js";
import { channels } from "./mask-layer.js";
import {
  bitsExtent,
  bitsFrom,
  combine,
  joinBoxes,
  ringOffset,
  smoothPoint,
  stampSegment,
} from "./mask-pixels.js";
import { bitsTouch } from "./mask-pieces.js";

/**
 * Start a stroke at a point.
 * @param {Object} s - the state of the editor.
 * @param {"brush"|"eraser"} mode - paint or erase.
 * @param {number[]} point - relative, where it starts.
 * @param {Object} how - the pointer: `{id, touch, keyboard, join, lineFrom}`; `join` (Shift held) adds the stroke to
 *   the selected mask even when it does not touch it, `lineFrom` is the last stamp a Shift+click draws a line from.
 * @returns {boolean} true when the stroke started.
 */
export function begin(s, mode, point, how) {
  const grid = s.layer.grid();
  if (s.buffer.length !== grid.width * grid.height) {
    s.buffer = new Uint8Array(grid.width * grid.height);
  }
  let targets;
  let classId;
  if (mode === "brush") {
    const target = brushTarget(s);
    const item = target ? s.host.classOf(target.class_id) : s.host.currentClass();
    if (!item) {
      return false;
    }
    targets = target ? [target] : [];
    classId = item.id;
  } else {
    const chosen = s.host.selected();
    if (chosen?.kind === "polygon") {
      s.host.offerConvert();  // the eraser works on masks: a selected polygon is converted first, on request
      return false;
    }
    targets = chosen?.kind === "mask" ? [chosen] : s.host.visible().filter((shape) => shape.kind === "mask");
    classId = chosen?.kind === "mask" ? chosen.class_id : null;
  }
  if (targets.some((target) => s.host.pixels(target) === undefined)) {
    s.host.say("ui.brush.loading");
    return false;
  }
  const single = targets.length === 1 || (mode === "brush" && targets.length === 0);
  const base = single && targets[0] ? valuesOfMasks(s, [targets[0]]) : null;
  s.stroke = { mode, targets, classId, single, base, box: null, last: onGrid(s, point), smoothed: onGrid(s, point), how, moved: false };
  const color = s.host.classOf(classId)?.color ?? "#808080";
  s.layer.stroke.style.opacity = String(s.host.alpha());
  const context = s.layer.stroke.getContext("2d");
  context.clearRect(0, 0, s.layer.stroke.width, s.layer.stroke.height);
  if (single && targets[0]) {
    const bits = s.host.pixels(targets[0]);
    if (bits) {
      context.drawImage(s.layer.tinted(bits, color), bits.x, bits.y);
    }
  }
  s.stroke.color = channels(color);
  s.host.drawMasks();
  paintSegment(s, s.stroke.last, s.stroke.last);
  return true;
}

/**
 * Paint a segment of the stroke and show it.
 * @param {Object} s - the state of the editor.
 * @param {number[]} from - on the grid.
 * @param {number[]} to - on the grid.
 */
function paintSegment(s, from, to) {
  const grid = s.layer.grid();
  const radius = (s.size * grid.scale) / 2;
  const box = stampSegment(s.buffer, grid, from, to, radius);
  if (box === null) {
    return;
  }
  s.stroke.box = joinBoxes(s.stroke.box, box);
  showPart(s, box);
}

/**
 * Tell what a pixel of the grid shows while the stroke is painted.
 * @param {Object} s - the state of the editor.
 * @param {number} index - the pixel.
 * @returns {boolean} true when it is set.
 */
function shownAt(s, index) {
  const set = s.stroke.base ? s.stroke.base[index] === 1 : false;
  const painted = s.buffer[index] === 1;
  if (s.stroke.mode === "eraser") {
    return set && !painted;
  }
  return set || painted;
}

/**
 * Show a part of the stroke: on its own canvas for one mask, or erased from the layer for every mask.
 * @param {Object} s - the state of the editor.
 * @param {{x: number, y: number, w: number, h: number}} box - the part, on the grid.
 */
function showPart(s, box) {
  const grid = s.layer.grid();
  if (s.stroke.single) {
    const context = s.layer.stroke.getContext("2d");
    const picture = context.createImageData(box.w, box.h);
    const [r, g, b] = s.stroke.color;
    for (let row = 0; row < box.h; row += 1) {
      for (let column = 0; column < box.w; column += 1) {
        if (shownAt(s, (box.y + row) * grid.width + box.x + column)) {
          picture.data.set([r, g, b, 255], (row * box.w + column) * 4);
        }
      }
    }
    context.putImageData(picture, box.x, box.y);
    return;
  }
  const hole = document.createElement("canvas");
  hole.width = box.w;
  hole.height = box.h;
  const context = hole.getContext("2d");
  const picture = context.createImageData(box.w, box.h);
  for (let row = 0; row < box.h; row += 1) {
    for (let column = 0; column < box.w; column += 1) {
      if (s.buffer[(box.y + row) * grid.width + box.x + column]) {
        picture.data[(row * box.w + column) * 4 + 3] = 255;
      }
    }
  }
  context.putImageData(picture, 0, 0);
  const shown = s.layer.element.getContext("2d");
  shown.globalCompositeOperation = "destination-out";
  shown.drawImage(hole, box.x, box.y);
  shown.globalCompositeOperation = "source-over";
}

/**
 * Move the stroke to a point (smoothed when Smooth strokes is on).
 * @param {Object} s - the state of the editor.
 * @param {number[]} point - relative.
 * @param {boolean} [exact=false] - no smoothing (a straight stroke or a key).
 */
export function extend(s, point, exact = false) {
  const raw = onGrid(s, point);
  const next = exact ? raw : smoothPoint(s.stroke.smoothed, raw, s.smooth);
  paintSegment(s, s.stroke.last, next);
  s.stroke.last = next;
  s.stroke.smoothed = next;
  s.stroke.moved = true;
}

/**
 * Paint a straight line from a point to where the stroke began (Shift+click: a line from the last stamp).
 * @param {Object} s - the state of the editor.
 * @param {number[]} from - relative, where the line starts.
 */
export function lineTo(s, from) {
  paintSegment(s, onGrid(s, from), s.stroke.last);
}

/**
 * Clear the stroke from the buffer and its canvas.
 * @param {Object} s - the state of the editor.
 */
function clearStroke(s) {
  if (s.stroke?.box) {
    const grid = s.layer.grid();
    for (let row = s.stroke.box.y; row < s.stroke.box.y + s.stroke.box.h; row += 1) {
      s.buffer.fill(0, row * grid.width + s.stroke.box.x, row * grid.width + s.stroke.box.x + s.stroke.box.w);
    }
  }
  s.layer.stroke.getContext("2d").clearRect(0, 0, s.layer.stroke.width, s.layer.stroke.height);
  s.stroke = null;
}

/**
 * Drop the stroke being painted (a second finger, Esc while dragging, a change of image).
 * @param {Object} s - the state of the editor.
 * @returns {boolean} true when there was one.
 */
export function cancel(s) {
  if (s.stroke === null) {
    return false;
  }
  clearStroke(s);
  s.pen = false;
  s.host.drawMasks();
  s.host.paintHud();
  return true;
}

/**
 * Give a mask its new pixels in a list (or take it out when none are left).
 * @param {Object} s - the state of the editor.
 * @param {Object[]} list - the shapes.
 * @param {Object} mask - the mask.
 * @param {Object|null} bits - its new pixels.
 * @returns {Object[]} the new list.
 */
function withBits(s, list, mask, bits) {
  if (bits === null) {
    return list.filter((shape) => shape.id !== mask.id);
  }
  return list.map((shape) => (shape.id === mask.id ? { ...shape, bits, ...bitsExtent(bits) } : shape));
}

/**
 * End the stroke: work out the new pixels of each mask it changed and hand the new list to the editor.
 * @param {Object} s - the state of the editor.
 */
export function finish(s) {
  const done = s.stroke;
  if (done === null) {
    return;
  }
  const grid = s.layer.grid();
  s.lastStamp = [done.last[0] / grid.width, done.last[1] / grid.height];
  if (done.box === null) {
    clearStroke(s);
    s.host.drawMasks();
    return;
  }
  const part = done.box;
  const values = new Uint8Array(part.w * part.h);
  for (let row = 0; row < part.h; row += 1) {
    const from = (part.y + row) * grid.width + part.x;
    values.set(s.buffer.subarray(from, from + part.w), row * part.w);
  }
  const painted = bitsFrom(values, part, grid);
  let list = s.host.shapes();
  let kind = "paint";
  let select;
  if (done.mode === "brush") {
    const target = done.targets[0] ?? null;
    const joined = target !== null && (done.how.join === true || bitsTouch(s.host.pixels(target), painted));
    if (joined) {
      const next = combine(s.host.pixels(target), painted, "union");
      list = next === s.host.pixels(target) ? list : withBits(s, list, target, next);
      select = target.id;
    } else if (painted) {
      if (target) {
        s.host.say("ui.brush.new_shape");  // a stroke apart from the selected mask is a new object of its class
      }
      const made = { id: s.host.newId(), kind: "mask", class_id: done.classId, source: "human", bits: painted, ...bitsExtent(painted) };
      list = [...list, made];
      select = made.id;
      kind = "mask";
    }
  } else {
    kind = "erase";
    for (const target of done.targets) {
      const before = s.host.pixels(target);
      const after = combine(before, painted, "subtract");
      if (after !== before) {
        list = withBits(s, list, target, after);
      }
    }
    const chosen = s.host.selected();
    select = chosen && list.some((shape) => shape.id === chosen.id) ? chosen.id : null;
  }
  clearStroke(s);
  if (list === s.host.shapes()) {
    if (kind === "erase") {
      s.host.say(s.host.hasGuesses() ? "ui.brush.erase_suggestion" : "ui.brush.erase_nothing");  // never a silent stroke
    }
    s.host.drawMasks();
    return;
  }
  s.host.commit(list, kind, select);
}

/**
 * Fill the holes of the target: the selected mask, or the region of the current class (`Shift+F`, Fill holes).
 * @param {Object} s - the state of the editor.
 * @returns {boolean} true when the key was used.
 */
export function fillHolesOfTarget(s) {
  const target = brushTarget(s) ?? (s.host.selected()?.kind === "mask" ? s.host.selected() : null);
  const bits = target ? s.host.pixels(target) : null;
  if (!bits) {
    s.host.say("ui.brush.holes.no_target");
    return true;
  }
  const filled = fillHoles(bits);
  if (filled === bits) {
    s.host.say("ui.brush.holes.none");
    return true;
  }
  s.host.commit(withBits(s, s.host.shapes(), target, filled), "fill", target.id);
  return true;
}

/**
 * Fill inside a closed outline of a mask around a point (Alt+click with the brush).
 * @param {Object} s - the state of the editor.
 * @param {number[]} point - relative.
 */
export function fillAt(s, point) {
  const [px, py] = onGrid(s, point);
  const target = brushTarget(s);
  const candidates = target ? [target] : s.host.visible().filter((shape) => shape.kind === "mask").reverse();
  for (const mask of candidates) {
    const bits = s.host.pixels(mask);
    const filled = bits ? fillInside(bits, px, py) : null;
    if (filled) {
      s.host.commit(withBits(s, s.host.shapes(), mask, filled), "fill", mask.id);
      return;
    }
  }
  s.host.say("ui.brush.no_outline");
}

/**
 * Turn a pointer into the point the brush paints at: the pointer itself, or the ring offset from a finger.
 * @param {Object} s - the state of the editor.
 * @param {PointerEvent} event - the event.
 * @returns {{point: number[], finger: number[]|null}} relative points.
 */
export function brushPoint(s, event) {
  const finger = s.host.toImage(event);
  if (event.pointerType !== "touch" || s.underFinger) {
    return { point: finger, finger: null };
  }
  const canvas = s.surface.closest(".canvas") ?? s.surface;
  const offset = ringOffset(event.clientY, canvas.getBoundingClientRect().top, OFFSET_PX);
  return { point: s.host.toImage({ clientX: event.clientX, clientY: event.clientY + offset }), finger };
}
