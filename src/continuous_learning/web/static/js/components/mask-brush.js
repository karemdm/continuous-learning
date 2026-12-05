/**
 * The brush (`R`) and the eraser (`E`) of the segmentation types (issue #226, docs/UX.md 4.1, design of issue #203
 * sections 3, 7, 11 and 12). The polygon editor (`polygon-editor.js`) makes it and hands it the shapes, the selection
 * and the mask layer; every finished stroke goes back through the editor's `commit`, so undo, the Shapes list and the
 * saves work as for polygons (one undo step per stroke).
 *
 * The size is in pixels of the image (1 to 300, a log slider, a field, `[` and `]` by 15 %, Shift 50 %, presets S, M
 * and L). A ring shows it at the zoom now, in the outline sandwich (white, class colour, black, a centre dot); the
 * eraser's ring is white and black with a minus. A click stamps one disc, a drag paints, Shift+click draws a straight
 * stroke from the last stamp, the right button erases with the brush, Alt+click fills inside a closed outline. With
 * the canvas focused the arrows move the ring and Enter lowers or lifts the pen (arrows then paint). On a finger the
 * ring sits 56 px above it (below it near the top of the canvas); a second finger drops the stroke; while a pen is
 * near, fingers do not paint.
 *
 * Instance types: a stroke paints the selected mask, or a new one with the current class; Esc or Done ends the object.
 * Semantic types: a stroke paints the region of the current class and takes its pixels from the other classes, unless
 * "Protect other classes" is on. The eraser takes pixels from the selected mask, or from every mask it crosses.
 * @module components/mask-brush
 */

import { el } from "../shell/dom.js";
import { formatNumber } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { readSetting, writeSetting } from "../shell/store.js";
import { channels } from "./mask-layer.js";
import {
  PRESETS,
  SIZE_DEFAULT,
  SIZE_MAX,
  SIZE_MIN,
  SLIDER_STEPS,
  SMOOTH_DEFAULT,
  SMOOTH_MAX,
  RING_MIN_PX,
  bitsExtent,
  bitsFrom,
  clampSize,
  combine,
  fillHoles,
  fillInside,
  joinBoxes,
  paintInto,
  presetSize,
  ringOffset,
  sizeOfSlider,
  sliderOfSize,
  smoothPoint,
  stampSegment,
  stepSize,
} from "./mask-pixels.js";

/** While a pen was seen this recently, a finger does not paint (a palm resting on the screen). */
const PEN_MS = 1500;
/** The ring sits this far from a finger (`--brush-offset-touch`). */
export const OFFSET_PX = 56;
/** A reduced working grid below this scale shows the quiet strip "Painting at reduced detail". */
const REDUCED_SCALE = 0.5;
/** The names of the presets, for their tooltips. */
const PRESET_TEXTS = { S: "ui.brush.preset.small", M: "ui.brush.preset.medium", L: "ui.brush.preset.large" };
const SIZE_KEY = "brush_size";
const SMOOTH_KEY = "brush_smooth";
const PROTECT_KEY = "brush_protect";
const FINGER_KEY = "brush_under_finger";

/**
 * Read a number setting within limits.
 * @param {string} key - the setting.
 * @param {number} fallback - the value when it is not set.
 * @param {number} low - the lowest value.
 * @param {number} high - the highest value.
 * @returns {number} the value.
 */
function readNumber(key, fallback, low, high) {
  const value = Number(readSetting(key, String(fallback)));
  return Number.isFinite(value) ? Math.min(high, Math.max(low, Math.round(value))) : fallback;
}

/**
 * Create the brush.
 * @param {Object} host - what the editor gives it.
 * @param {HTMLElement} host.surface - the surface of the shapes.
 * @param {Object} host.layer - the mask layer (`mask-layer.js`).
 * @param {boolean} host.semantic - true in a semantic type (one region per class).
 * @param {Function} host.shapes - gives the shapes now.
 * @param {Function} host.visible - gives the shapes that are not hidden.
 * @param {Function} host.selected - gives the selected shape, or null.
 * @param {Function} host.currentClass - gives the class a new mask takes, or null.
 * @param {Function} host.classOf - gives the class of an id.
 * @param {Function} host.digitOf - gives the shortcut digit of a class id, or null.
 * @param {Function} host.pixels - gives the bits of a mask (undefined while they are read, null when none).
 * @param {Function} host.image - gives the size of the image, pixels.
 * @param {Function} host.scale - gives the size of the image on screen, pixels.
 * @param {Function} host.toImage - turns a pointer into a relative point.
 * @param {Function} host.newId - gives a new id.
 * @param {Function} host.commit - takes the new list of shapes, the kind of change and the id to select.
 * @param {Function} host.alpha - gives the opacity of the selected mask.
 * @param {Function} host.drawMasks - draws the mask layer again.
 * @param {Function} host.paintHud - writes the HUD again.
 * @param {Function} host.say - shows and says a short sentence (`key`, `params`).
 * @param {Function} host.coarse - tells whether a finger is the pointer.
 * @param {Function} host.rasterize - draws polygons onto values of the grid (for Protect other classes).
 * @returns {Object} the brush: `options`, `setTool`, `tool`, `active`, `painting`, `hidden`, `hud`, `resize`,
 *   `penToggle`, `penMove`, `penDown`, `escape`, `cancel`, `fillHoles`, `setZoom`, `refresh` and `size`.
 */
export function createMaskBrush(host) {
  const { surface, layer, semantic } = host;
  let tool = "select";
  let size = readNumber(SIZE_KEY, SIZE_DEFAULT, SIZE_MIN, SIZE_MAX);
  let smooth = readNumber(SMOOTH_KEY, SMOOTH_DEFAULT, 0, SMOOTH_MAX);
  let protect = readSetting(PROTECT_KEY, "off") === "on";
  let underFinger = readSetting(FINGER_KEY, "off") === "on";
  /** Where the ring is: relative `[x, y]`, or null before the pointer or a key placed it. */
  let cursor = null;
  /** The last stamp, for Shift+click. */
  let lastStamp = null;
  let pen = false;
  let penSeenAt = -Infinity;
  /** The stroke being painted, or null. */
  let stroke = null;
  /** The values of a stroke on the whole grid, kept between strokes (cleared where the last one went). */
  let buffer = new Uint8Array(0);
  const fingers = new Set();
  let showRing = false;
  /** The keys moved the ring last (the HUD then says whether the pen is up or down). */
  let byKeys = false;

  const ring = el("span", { class: "brush-ring", hidden: true, "aria-hidden": "true" });
  const leader = el("span", { class: "brush-leader", hidden: true, "aria-hidden": "true" });
  surface.append(leader, ring);

  const brushButton = el("button", { type: "button", class: "segmented-btn brush-mode", "data-tool": "brush", "aria-pressed": "true" });
  const eraserButton = el("button", { type: "button", class: "segmented-btn brush-mode", "data-tool": "eraser", "aria-pressed": "false" });
  const modes = el("div", { class: "segmented brush-modes", role: "group" }, brushButton, eraserButton);
  const sizeSlider = el("input", { type: "range", class: "brush-size-slider", min: "0", max: String(SLIDER_STEPS), step: "1" });
  const sizeField = el("input", { type: "number", class: "input input-sm brush-size-field", min: String(SIZE_MIN), max: String(SIZE_MAX), step: "1", inputmode: "numeric" });
  const sizeUnit = el("span", { class: "brush-unit", text: "px" });
  const sizeLabel = el("label", { class: "brush-field" }, el("span", { class: "brush-field-name" }), sizeSlider);
  const presets = el("div", { class: "segmented brush-presets", role: "group" }, ...Object.keys(PRESETS).map((name) => el("button", { type: "button", class: "segmented-btn brush-preset", "data-preset": name, text: name })));
  const smoothSlider = el("input", { type: "range", class: "brush-smooth-slider", min: "0", max: String(SMOOTH_MAX), step: "1" });
  const smoothValue = el("span", { class: "brush-smooth-value" });
  const smoothLabel = el("label", { class: "brush-field" }, el("span", { class: "brush-field-name" }), smoothSlider, smoothValue);
  const protectBox = el("input", { type: "checkbox", class: "brush-protect" });
  const protectLabel = el("label", { class: "poly-option brush-protect-option", hidden: !semantic }, protectBox, el("span"));
  const fingerBox = el("input", { type: "checkbox", class: "brush-finger" });
  const fingerLabel = el("label", { class: "poly-option brush-finger-option" }, fingerBox, el("span"));
  const holesButton = el("button", { type: "button", class: "btn btn-secondary btn-sm brush-holes" });
  const reduced = el("span", { class: "brush-reduced", hidden: true });
  const options = el("div", { class: "brush-options", hidden: true }, modes, sizeLabel, sizeField, sizeUnit, presets, smoothLabel, protectLabel, fingerLabel, holesButton, reduced);

  brushButton.addEventListener("click", () => setTool("brush"));
  eraserButton.addEventListener("click", () => setTool("eraser"));
  sizeSlider.addEventListener("input", () => setSize(sizeOfSlider(Number(sizeSlider.value)), false));
  sizeField.addEventListener("change", () => setSize(Number(sizeField.value) || size, false));
  presets.addEventListener("click", (event) => {
    const button = event.target.closest(".brush-preset");
    if (button) {
      setSize(presetSize(button.dataset.preset, screenPerPixel()), false);
    }
  });
  smoothSlider.addEventListener("input", () => {
    smooth = Number(smoothSlider.value);
    writeSetting(SMOOTH_KEY, String(smooth));
    paintOptions();
  });
  protectBox.addEventListener("change", () => {
    protect = protectBox.checked;
    writeSetting(PROTECT_KEY, protect ? "on" : "off");
  });
  fingerBox.addEventListener("change", () => {
    underFinger = fingerBox.checked;
    writeSetting(FINGER_KEY, underFinger ? "on" : "off");
  });
  holesButton.addEventListener("click", () => fillHolesOfTarget());

  /**
   * Tell how many screen pixels one pixel of the image is now.
   * @returns {number} the ratio.
   */
  function screenPerPixel() {
    return host.scale().width / host.image().width;
  }

  /**
   * Change the size of the brush, keep it and show it.
   * @param {number} next - the size asked for, pixels of the image.
   * @param {boolean} clamp - keep the ring between 4 and 400 screen pixels (keys and presets).
   */
  function setSize(next, clamp) {
    const kept = Math.min(SIZE_MAX, Math.max(SIZE_MIN, Math.round(next)));
    size = clamp ? clampSize(kept, screenPerPixel()) : kept;
    writeSetting(SIZE_KEY, String(size));
    paintOptions();
    placeRing();
    host.paintHud();
  }

  /**
   * Write the values of the option strip.
   */
  function paintOptions() {
    brushButton.setAttribute("aria-pressed", String(tool === "brush"));
    eraserButton.setAttribute("aria-pressed", String(tool === "eraser"));
    sizeSlider.value = String(sliderOfSize(size));
    if (document.activeElement !== sizeField) {
      sizeField.value = String(size);
    }
    smoothSlider.value = String(smooth);
    smoothValue.textContent = formatNumber(smooth);
    protectBox.checked = protect;
    fingerBox.checked = underFinger;
    reduced.hidden = layer.grid().scale >= REDUCED_SCALE;
  }

  /**
   * Give the target of the brush: the selected mask, or in a semantic type the region of the current class.
   * @returns {Object|null} the mask, or null (a new one is made).
   */
  function brushTarget() {
    const chosen = host.selected();
    if (semantic) {
      const item = host.currentClass();
      const own = host.visible().filter((shape) => shape.kind === "mask" && shape.class_id === item?.id);
      return chosen?.kind === "mask" && chosen.class_id === item?.id ? chosen : own[own.length - 1] ?? null;
    }
    return chosen?.kind === "mask" ? chosen : null;
  }

  /**
   * Place the ring (and the leader line of a finger) where the brush is.
   * @param {number[]|null} [finger] - the finger, relative, when the ring is offset from it.
   */
  function placeRing(finger = null) {
    const shown = showRing && cursor !== null && (tool === "brush" || tool === "eraser");
    ring.hidden = !shown;
    leader.hidden = !shown || finger === null;
    if (!shown) {
      return;
    }
    const screen = size * screenPerPixel();
    const color = host.classOf(stroke?.classId ?? host.currentClass()?.id)?.color ?? "#808080";
    ring.style.left = `${cursor[0] * 100}%`;
    ring.style.top = `${cursor[1] * 100}%`;
    ring.style.width = `${(size / host.image().width) * 100}%`;
    ring.style.height = `${(size / host.image().height) * 100}%`;
    ring.style.setProperty("--c", color);
    ring.classList.toggle("is-eraser", stroke ? stroke.mode === "eraser" : tool === "eraser");
    ring.classList.toggle("is-tiny", screen < RING_MIN_PX);
    if (finger !== null) {
      leader.style.left = `${cursor[0] * 100}%`;
      leader.style.top = `${Math.min(cursor[1], finger[1]) * 100}%`;
      leader.style.height = `${Math.abs(cursor[1] - finger[1]) * 100}%`;
    }
  }

  /**
   * Turn a relative point into a point of the grid.
   * @param {number[]} point - relative `[x, y]`.
   * @returns {number[]} `[x, y]` on the grid.
   */
  function onGrid(point) {
    const grid = layer.grid();
    return [point[0] * grid.width, point[1] * grid.height];
  }

  /**
   * Give the values of a list of masks on the whole grid (1 where any is set).
   * @param {Object[]} masks - the masks.
   * @returns {Uint8Array} the values.
   */
  function valuesOfMasks(masks) {
    const grid = layer.grid();
    const values = new Uint8Array(grid.width * grid.height);
    const whole = { x: 0, y: 0, w: grid.width, h: grid.height };
    for (const mask of masks) {
      paintInto(host.pixels(mask), values, whole);
    }
    return values;
  }

  /**
   * Start a stroke at a point.
   * @param {"brush"|"eraser"} mode - paint or erase.
   * @param {number[]} point - relative, where it starts.
   * @param {Object} how - the pointer: `{id, touch, keyboard}`.
   * @returns {boolean} true when the stroke started.
   */
  function begin(mode, point, how) {
    const grid = layer.grid();
    if (buffer.length !== grid.width * grid.height) {
      buffer = new Uint8Array(grid.width * grid.height);
    }
    let targets;
    let classId;
    if (mode === "brush") {
      const target = brushTarget();
      const item = target ? host.classOf(target.class_id) : host.currentClass();
      if (!item) {
        return false;
      }
      targets = target ? [target] : [];
      classId = item.id;
    } else {
      const chosen = host.selected();
      targets = chosen?.kind === "mask" ? [chosen] : host.visible().filter((shape) => shape.kind === "mask");
      classId = chosen?.kind === "mask" ? chosen.class_id : null;
    }
    if (targets.some((target) => host.pixels(target) === undefined)) {
      host.say("ui.brush.loading");
      return false;
    }
    const single = targets.length === 1 || (mode === "brush" && targets.length === 0);
    const base = single && targets[0] ? valuesOfMasks([targets[0]]) : null;
    let others = null;
    if (mode === "brush" && semantic && protect) {
      const apart = host.visible().filter((shape) => shape.class_id !== classId);
      others = valuesOfMasks(apart.filter((shape) => shape.kind === "mask"));
      host.rasterize(apart.filter((shape) => shape.kind === "polygon"), others, grid);
    }
    stroke = { mode, targets, classId, single, base, others, box: null, last: onGrid(point), smoothed: onGrid(point), how, moved: false };
    const color = host.classOf(classId)?.color ?? "#808080";
    layer.stroke.style.opacity = String(host.alpha());
    const context = layer.stroke.getContext("2d");
    context.clearRect(0, 0, layer.stroke.width, layer.stroke.height);
    if (single && targets[0]) {
      const bits = host.pixels(targets[0]);
      if (bits) {
        context.drawImage(layer.tinted(bits, color), bits.x, bits.y);
      }
    }
    stroke.color = channels(color);
    host.drawMasks();
    paintSegment(stroke.last, stroke.last);
    return true;
  }

  /**
   * Paint a segment of the stroke and show it.
   * @param {number[]} from - on the grid.
   * @param {number[]} to - on the grid.
   */
  function paintSegment(from, to) {
    const grid = layer.grid();
    const radius = (size * grid.scale) / 2;
    const box = stampSegment(buffer, grid, from, to, radius);
    if (box === null) {
      return;
    }
    stroke.box = joinBoxes(stroke.box, box);
    showPart(box);
  }

  /**
   * Tell what a pixel of the grid shows while the stroke is painted.
   * @param {number} index - the pixel.
   * @returns {boolean} true when it is set.
   */
  function shownAt(index) {
    const set = stroke.base ? stroke.base[index] === 1 : false;
    const painted = buffer[index] === 1;
    if (stroke.mode === "eraser") {
      return set && !painted;
    }
    return set || (painted && !(stroke.others && stroke.others[index] === 1));
  }

  /**
   * Show a part of the stroke: on its own canvas for one mask, or erased from the layer for every mask.
   * @param {{x: number, y: number, w: number, h: number}} box - the part, on the grid.
   */
  function showPart(box) {
    const grid = layer.grid();
    if (stroke.single) {
      const context = layer.stroke.getContext("2d");
      const picture = context.createImageData(box.w, box.h);
      const [r, g, b] = stroke.color;
      for (let row = 0; row < box.h; row += 1) {
        for (let column = 0; column < box.w; column += 1) {
          if (shownAt((box.y + row) * grid.width + box.x + column)) {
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
        if (buffer[(box.y + row) * grid.width + box.x + column]) {
          picture.data[(row * box.w + column) * 4 + 3] = 255;
        }
      }
    }
    context.putImageData(picture, 0, 0);
    const shown = layer.element.getContext("2d");
    shown.globalCompositeOperation = "destination-out";
    shown.drawImage(hole, box.x, box.y);
    shown.globalCompositeOperation = "source-over";
  }

  /**
   * Move the stroke to a point (smoothed when Smooth strokes is on).
   * @param {number[]} point - relative.
   * @param {boolean} [exact=false] - no smoothing (a straight stroke or a key).
   */
  function extend(point, exact = false) {
    const raw = onGrid(point);
    const next = exact ? raw : smoothPoint(stroke.smoothed, raw, smooth);
    paintSegment(stroke.last, next);
    stroke.last = next;
    stroke.smoothed = next;
    stroke.moved = true;
  }

  /**
   * Clear the stroke from the buffer and its canvas.
   */
  function clearStroke() {
    if (stroke?.box) {
      const grid = layer.grid();
      for (let row = stroke.box.y; row < stroke.box.y + stroke.box.h; row += 1) {
        buffer.fill(0, row * grid.width + stroke.box.x, row * grid.width + stroke.box.x + stroke.box.w);
      }
    }
    layer.stroke.getContext("2d").clearRect(0, 0, layer.stroke.width, layer.stroke.height);
    stroke = null;
  }

  /**
   * Drop the stroke being painted (a second finger, Esc while dragging, a change of image).
   * @returns {boolean} true when there was one.
   */
  function cancel() {
    if (stroke === null) {
      return false;
    }
    clearStroke();
    pen = false;
    host.drawMasks();
    host.paintHud();
    return true;
  }

  /**
   * Give a mask its new pixels in a list (or take it out when none are left).
   * @param {Object[]} list - the shapes.
   * @param {Object} mask - the mask.
   * @param {Object|null} bits - its new pixels.
   * @returns {Object[]} the new list.
   */
  function withBits(list, mask, bits) {
    if (bits === null) {
      return list.filter((shape) => shape.id !== mask.id);
    }
    return list.map((shape) => (shape.id === mask.id ? { ...shape, bits, ...bitsExtent(bits) } : shape));
  }

  /**
   * End the stroke: work out the new pixels of each mask it changed and hand the new list to the editor.
   */
  function finish() {
    const done = stroke;
    if (done === null) {
      return;
    }
    const grid = layer.grid();
    lastStamp = [done.last[0] / grid.width, done.last[1] / grid.height];
    if (done.box === null) {
      clearStroke();
      host.drawMasks();
      return;
    }
    const part = done.box;
    const values = new Uint8Array(part.w * part.h);
    for (let row = 0; row < part.h; row += 1) {
      const from = (part.y + row) * grid.width + part.x;
      values.set(buffer.subarray(from, from + part.w), row * part.w);
    }
    const painted = bitsFrom(values, part, grid);
    let list = host.shapes();
    let kind = "paint";
    let select;
    if (done.mode === "brush") {
      let added = painted;
      if (done.others && painted) {
        const kept = new Uint8Array(part.w * part.h);
        for (let row = 0; row < part.h; row += 1) {
          for (let column = 0; column < part.w; column += 1) {
            const index = (part.y + row) * grid.width + part.x + column;
            kept[row * part.w + column] = buffer[index] && !done.others[index] ? 1 : 0;
          }
        }
        added = bitsFrom(kept, part, grid);
      }
      const target = done.targets[0] ?? null;
      if (target) {
        const next = combine(host.pixels(target), added, "union");
        list = next === host.pixels(target) ? list : withBits(list, target, next);
        select = target.id;
      } else if (added) {
        const made = { id: host.newId(), kind: "mask", class_id: done.classId, source: "human", bits: added, ...bitsExtent(added) };
        list = [...list, made];
        select = made.id;
        kind = "mask";
      }
      if (semantic && !protect && painted) {
        for (const shape of host.visible()) {
          if (shape.kind === "mask" && shape.class_id !== done.classId) {
            const before = host.pixels(shape);
            const after = combine(before, painted, "subtract");
            if (after !== before) {
              list = withBits(list, shape, after);
            }
          }
        }
      }
    } else {
      kind = "erase";
      for (const target of done.targets) {
        const before = host.pixels(target);
        const after = combine(before, painted, "subtract");
        if (after !== before) {
          list = withBits(list, target, after);
        }
      }
      const chosen = host.selected();
      select = chosen && list.some((shape) => shape.id === chosen.id) ? chosen.id : null;
    }
    clearStroke();
    if (list === host.shapes()) {
      host.drawMasks();
      return;
    }
    host.commit(list, kind, select);
  }

  /**
   * Fill the holes of the target: the selected mask, or the region of the current class (`Shift+F`, Fill holes).
   * @returns {boolean} true when the key was used.
   */
  function fillHolesOfTarget() {
    const target = brushTarget() ?? (host.selected()?.kind === "mask" ? host.selected() : null);
    const bits = target ? host.pixels(target) : null;
    if (!bits) {
      host.say("ui.brush.holes.no_target");
      return true;
    }
    const filled = fillHoles(bits);
    if (filled === bits) {
      host.say("ui.brush.holes.none");
      return true;
    }
    host.commit(withBits(host.shapes(), target, filled), "fill", target.id);
    return true;
  }

  /**
   * Fill inside a closed outline of a mask around a point (Alt+click with the brush).
   * @param {number[]} point - relative.
   */
  function fillAt(point) {
    const [px, py] = onGrid(point);
    const target = brushTarget();
    const candidates = target ? [target] : host.visible().filter((shape) => shape.kind === "mask").reverse();
    for (const mask of candidates) {
      const bits = host.pixels(mask);
      const filled = bits ? fillInside(bits, px, py) : null;
      if (filled) {
        host.commit(withBits(host.shapes(), mask, filled), "fill", mask.id);
        return;
      }
    }
    host.say("ui.brush.no_outline");
  }

  /**
   * Turn a pointer into the point the brush paints at: the pointer itself, or the ring offset from a finger.
   * @param {PointerEvent} event - the event.
   * @returns {{point: number[], finger: number[]|null}} relative points.
   */
  function brushPoint(event) {
    const finger = host.toImage(event);
    if (event.pointerType !== "touch" || underFinger) {
      return { point: finger, finger: null };
    }
    const canvas = surface.closest(".canvas") ?? surface;
    const offset = ringOffset(event.clientY, canvas.getBoundingClientRect().top, OFFSET_PX);
    return { point: host.toImage({ clientX: event.clientX, clientY: event.clientY + offset }), finger };
  }

  surface.addEventListener("pointerdown", (event) => {
    if (event.pointerType === "pen") {
      penSeenAt = event.timeStamp;
    }
    if (tool !== "brush" && tool !== "eraser") {
      return;
    }
    byKeys = false;
    if (event.pointerType === "touch") {
      if (event.isPrimary) {
        fingers.clear();
      }
      fingers.add(event.pointerId);
      if (fingers.size > 1) {
        cancel();  // a second finger pinches or pans: the stroke in progress goes away
        return;
      }
      if (event.timeStamp - penSeenAt < PEN_MS) {
        return;  // a pen is near: a finger (a resting palm) does not paint
      }
    }
    const erase = event.button === 2 || event.button === 5;
    if (event.button !== 0 && !erase) {
      return;
    }
    event.stopPropagation();
    const { point, finger } = brushPoint(event);
    cursor = point;
    showRing = true;
    if (event.altKey && tool === "brush" && !erase) {
      fillAt(point);
      return;
    }
    if (stroke !== null) {
      finish();
    }
    const mode = erase || tool === "eraser" ? "eraser" : "brush";
    const from = event.shiftKey && lastStamp !== null && event.pointerType !== "touch" ? lastStamp : null;
    if (!begin(mode, from ?? point, { id: event.pointerId, touch: event.pointerType === "touch", keyboard: false })) {
      return;
    }
    if (from !== null) {
      extend(point, true);
    }
    surface.setPointerCapture(event.pointerId);
    placeRing(finger);
  });

  surface.addEventListener("pointermove", (event) => {
    if (event.pointerType === "pen") {
      penSeenAt = event.timeStamp;
    }
    if (tool !== "brush" && tool !== "eraser") {
      return;
    }
    if (event.pointerType === "touch" && (stroke === null || stroke.how.id !== event.pointerId)) {
      return;  // a finger does not hover
    }
    const { point, finger } = brushPoint(event);
    cursor = point;
    showRing = true;
    if (stroke !== null && stroke.how.id === event.pointerId) {
      extend(point);
    }
    placeRing(finger);
  });

  const release = (event) => {
    fingers.delete(event.pointerId);
    if (stroke === null || stroke.how.id !== event.pointerId) {
      return;
    }
    if (event.type === "pointercancel") {
      cancel();
    } else {
      if (stroke.moved) {
        extend(brushPoint(event).point, true);  // the smoothed stroke catches up with where the pointer let go
      }
      finish();
    }
    if (event.pointerType === "touch") {
      showRing = false;
    }
    placeRing();
  };
  surface.addEventListener("pointerup", release);
  surface.addEventListener("pointercancel", release);
  surface.addEventListener("pointerleave", () => {
    if (stroke === null && !pen) {
      showRing = false;
      placeRing();
    }
  });
  surface.addEventListener("contextmenu", (event) => {
    if (tool === "brush" || tool === "eraser") {
      event.preventDefault();  // the right button erases
    }
  });

  /**
   * Change the tool; a stroke in progress ends.
   * @param {string} next - the tool.
   */
  function setTool(next) {
    if (stroke !== null) {
      finish();
    }
    pen = false;
    tool = next;
    options.hidden = next !== "brush" && next !== "eraser";
    surface.dataset.tool = next;
    paintOptions();
    placeRing();
    host.paintHud();
  }

  /**
   * Write the texts of the option strip (again after a change of the language).
   */
  function refresh() {
    brushButton.textContent = t("ui.brush.tool.brush");
    eraserButton.textContent = t("ui.brush.tool.eraser");
    brushButton.title = t("ui.brush.tool.brush_hint");
    eraserButton.title = t("ui.brush.tool.eraser_hint");
    modes.setAttribute("aria-label", t("ui.brush.tool"));
    sizeLabel.querySelector(".brush-field-name").textContent = t("ui.brush.size");
    sizeSlider.setAttribute("aria-label", t("ui.brush.size"));
    sizeField.setAttribute("aria-label", t("ui.brush.size_px"));
    sizeField.title = t("ui.brush.size_hint");
    presets.setAttribute("aria-label", t("ui.brush.presets"));
    for (const button of presets.querySelectorAll(".brush-preset")) {
      button.title = t(PRESET_TEXTS[button.dataset.preset]);
    }
    smoothLabel.querySelector(".brush-field-name").textContent = t("ui.brush.smooth");
    smoothLabel.title = t("ui.brush.smooth_hint");
    smoothSlider.setAttribute("aria-label", t("ui.brush.smooth"));
    protectLabel.querySelector("span").textContent = t("ui.brush.protect");
    protectLabel.title = t("ui.brush.protect_hint");
    fingerLabel.querySelector("span").textContent = t("ui.brush.under_finger");
    holesButton.textContent = t("ui.brush.holes");
    holesButton.title = t("ui.brush.holes_hint");
    reduced.textContent = t("ui.brush.reduced");
    options.setAttribute("aria-label", t("ui.brush.options"));
    paintOptions();
  }

  refresh();
  return {
    options,
    setTool,
    tool: () => tool,
    active: () => tool === "brush" || tool === "eraser",
    painting: () => stroke !== null,
    /**
     * Give the id of the mask the stroke canvas shows instead of the layer (while one mask is painted).
     * @returns {string|null} the id, or null.
     */
    hidden: () => (stroke?.single && stroke.targets[0] ? stroke.targets[0].id : null),
    /**
     * Give what the HUD says with the brush or the eraser.
     * @param {boolean} focused - the canvas has the keyboard focus.
     * @returns {{key: string, params: Object, count: string}} the text key, its values and the counter text.
     */
    hud(focused) {
      const chosen = host.selected();
      const item = host.currentClass();
      const digit = item ? host.digitOf(item.id) : null;
      const name = item ? (digit === null ? item.name : `${item.name} (${digit})`) : "";
      const key = tool === "eraser" ? "ui.brush.hud.eraser" : chosen?.kind === "mask" && !semantic ? "ui.brush.hud.extend" : "ui.brush.hud.brush";
      const sizeText = t("ui.brush.size_value", { size: formatNumber(size) });
      const penText = focused && (pen || byKeys) ? t(pen ? "ui.brush.pen_down" : "ui.brush.pen_up") : "";
      const altText = tool === "brush" && !host.coarse() ? t("ui.brush.alt_hint") : "";
      return { key, params: { name, size: sizeText }, count: [sizeText, penText, altText].filter(Boolean).join(" · ") };
    },
    /**
     * Make the brush bigger or smaller (`[` and `]`).
     * @param {boolean} grow - true for bigger.
     * @param {boolean} big - Shift: 50 %.
     */
    resize(grow, big) {
      setSize(stepSize(size, grow, big), true);
    },
    /**
     * Lower or lift the keyboard pen (Enter): down then up without moving is one stamp; up ends the stroke.
     */
    penToggle() {
      byKeys = true;
      if (pen) {
        pen = false;
        finish();
      } else {
        cursor ??= [0.5, 0.5];
        showRing = true;
        pen = begin(tool === "eraser" ? "eraser" : "brush", cursor, { id: "keyboard", touch: false, keyboard: true });
      }
      placeRing();
      host.paintHud();
    },
    /**
     * Move the ring with the arrows; with the pen down it paints.
     * @param {number} dx - pixels of the image to the right.
     * @param {number} dy - pixels of the image down.
     */
    penMove(dx, dy) {
      byKeys = true;
      const image = host.image();
      cursor ??= [0.5, 0.5];
      cursor = [Math.min(1, Math.max(0, cursor[0] + dx / image.width)), Math.min(1, Math.max(0, cursor[1] + dy / image.height))];
      showRing = true;
      if (pen && stroke !== null) {
        extend(cursor, true);
      }
      placeRing();
    },
    penDown: () => pen,
    /**
     * Esc: lift the keyboard pen (ending its stroke), or drop a stroke being dragged.
     * @returns {boolean} true when there was one.
     */
    escape() {
      if (pen) {
        pen = false;
        finish();
        host.paintHud();
        return true;
      }
      return cancel();
    },
    cancel,
    fillHoles: fillHolesOfTarget,
    /**
     * Keep the ring at its size on screen after a zoom.
     */
    setZoom() {
      placeRing();
    },
    /**
     * Show or hide the ring when the canvas gets or loses the keyboard focus.
     * @param {boolean} on - the canvas has the focus.
     */
    setFocus(on) {
      if (on && cursor !== null) {
        showRing = true;
      }
      placeRing();
      host.paintHud();
    },
    refresh,
    size: () => size,
  };
}
