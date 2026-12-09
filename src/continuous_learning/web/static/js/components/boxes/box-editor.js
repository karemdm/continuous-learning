/**
 * The box editor of the Label workspace (docs/UX.md 4.1, design of issue #202 sections 1 to 3): it draws the boxes
 * of one image in the `labels` layer of the canvas and lets the person draw, select, move, resize and delete them.
 *
 * Boxes are HTML elements placed in percent of the frame (the rectangle the image covers), so zoom and pan move
 * them with the image. Every line is a constant number of screen pixels at any zoom: the layer gets `--zoom` and
 * the stylesheet divides the widths by it. A box is a 2 px class-colour outline between a 1 px black line inside
 * and a 1 px white line outside (3 px and 1.5 px on the selected or hovered box); the selected box also has a ring
 * of the same sandwich 3 px outside it and eight 12 px handles (24 px hit area, 44 px on touch). The class tag sits
 * outside, above the box, and steps aside when it would cover another box; the selected or hovered box shows it in
 * full. There is no minimum box size. From 41 boxes on an image the outlines take the thin step (1.5 px). Coordinates
 * are relative `[x, y, w, h]`.
 *
 * Tools: `select` (click selects, drag moves, handles resize, empty space pans when zoomed), `box` (drag draws a
 * box of the current class and keeps the tool, also from inside another box; a click on a suggestion or a box
 * selects it, as with `select`; two clicks on empty space, one per corner, draw a box without dragging) and `pan`
 * (the canvas takes the pointer). A drag shorter than 4
 * screen pixels is a click. Overlapping boxes follow `box-pick.js`: boxes are drawn largest first, a press takes
 * the selected box when it is under the pointer and else the smallest one there, and a click on the selected box
 * goes on to the next box under the pointer. Every finished change is handed to `onCommit` with the whole new list (the screen
 * keeps the undo history and saves); while dragging only the moved element is restyled, so 100 boxes stay smooth.
 * @module components/boxes/box-editor
 */

import { el } from "../../shell/dom.js";
import { formatNumber } from "../../shell/format.js";
import { t } from "../../shell/i18n.js";
import { icon } from "../../shell/icons.js";
import { boxesUnder, boxToolClick, clickTarget, drawOrder, pressTarget } from "../box-pick.js";
import { keepChipsInside } from "../chip-fit.js";
import { onColor } from "../class-chip.js";

/** The eight handles of a selected box: corners and sides. */
export const HANDLES = ["nw", "n", "ne", "e", "se", "s", "sw", "w"];
/** The stops of the `O` key (fill opacity in percent), the same for every kind of shape. */
export const OPACITY_STEPS = [0, 20, 35, 70, 100];
const CLICK_PX = 4;
/** A finger moves less than this before a touch stops being a tap (a fingertip is not a mouse pointer). */
export const TAP_TOUCH_PX = 8;
/** A hit area of a handle on touch, and the size under which a box keeps only its corners. */
export const TOUCH_HIT_PX = 44;
const CORNERS = ["nw", "ne", "se", "sw"];
const COARSE = "(pointer: coarse), (max-width: 767px)";
const MIN_IMAGE_PX = 6;
const CHIP_MIN_WIDTH = 48;
const CHIP_MIN_HEIGHT = 24;
const CHIP_ROOM = 22;
const RING_ROOM = 13;  // the chip of the selected box sits above its ring
const NEW_BOX_SHARE = 0.2;
const DUPLICATE_SHIFT = 0.02;  // a copy sits 2 % of the image right and down, so it does not hide the original
/** From this many boxes on one image the outlines take the thin step (1.5 px and a 1 px halo). */
export const DENSE_FROM = 41;

/**
 * Give the next stop of the opacity cycle, starting from the value now.
 * @param {number} value - the opacity now, 0 to 100.
 * @returns {number} the first stop above it, or 0 after the last one.
 */
export function nextOpacity(value) {
  return OPACITY_STEPS.find((step) => step > value) ?? OPACITY_STEPS[0];
}

/**
 * Pick the handle a finger meant: the nearest one within reach, so overlapping hit areas never take a wrong one.
 * A box under 44 px on a side keeps only its corners, and the reach is at most a third of its smaller side, so
 * the middle of a small box still moves it.
 * @param {{left: number, top: number, width: number, height: number}} rect - the box on screen.
 * @param {number} x - the finger, screen pixels.
 * @param {number} y - the finger, screen pixels.
 * @returns {string|null} one of `HANDLES`, or null when the finger is not on a handle.
 */
export function pickHandle(rect, x, y) {
  const reach = Math.min(TOUCH_HIT_PX / 2, Math.min(rect.width, rect.height) / 3);
  let best = null;
  let bestDistance = Infinity;
  for (const handle of handlesFor(rect.width, rect.height, true)) {
    const hx = rect.left + (handle.includes("w") ? 0 : handle.includes("e") ? rect.width : rect.width / 2);
    const hy = rect.top + (handle.includes("n") ? 0 : handle.includes("s") ? rect.height : rect.height / 2);
    const distance = Math.hypot(x - hx, y - hy);
    if (distance <= reach && distance < bestDistance) {
      best = handle;
      bestDistance = distance;
    }
  }
  return best;
}

/**
 * List the handles a selected box shows.
 * @param {number} width - the box on screen, pixels.
 * @param {number} height - the box on screen, pixels.
 * @param {boolean} coarse - true for a finger (touch or a phone screen).
 * @returns {string[]} all eight, or only the corners of a small box under a finger.
 */
function handlesFor(width, height, coarse) {
  return coarse && (width < TOUCH_HIT_PX || height < TOUCH_HIT_PX) ? CORNERS : HANDLES;
}

/**
 * Give an id no box of the image has used yet in this session.
 * @param {Iterable<string>} taken - the ids seen on the image (now and in its history).
 * @returns {string} `o<n>`, one more than the largest number taken.
 */
export function nextBoxId(taken) {
  let top = 0;
  for (const id of taken) {
    const match = /^o(\d+)$/.exec(id);
    if (match) {
      top = Math.max(top, Number(match[1]));
    }
  }
  return `o${top + 1}`;
}

/**
 * Keep a box inside the image and at least the minimum size.
 * @param {number[]} bbox - `[x, y, w, h]` relative.
 * @param {number} minW - the smallest width, relative.
 * @param {number} minH - the smallest height, relative.
 * @returns {number[]} the box inside `[0, 1]`.
 */
export function clampBox([x, y, w, h], minW, minH) {
  const width = Math.min(1, Math.max(minW, w));
  const height = Math.min(1, Math.max(minH, h));
  return [Math.min(1 - width, Math.max(0, x)), Math.min(1 - height, Math.max(0, y)), width, height];
}

/**
 * Place a moving edge against the fixed one on the same axis: the box follows the pointer, so an edge dragged past the
 * fixed one flips (the dragged side becomes the opposite one) and the box never gets under the minimum size.
 * @param {number} fixed - the edge that does not move, in `[0, 1]`.
 * @param {number} moving - where the pointer put the other edge, before the limits.
 * @param {number} min - the smallest size, relative.
 * @returns {number[]} the two edges, the lower one first.
 */
function spanEdges(fixed, moving, min) {
  const edge = Math.min(1, Math.max(0, moving));
  if (edge >= fixed) {
    const high = Math.min(1, Math.max(edge, fixed + min));
    return [Math.min(fixed, high - min), high];
  }
  const low = Math.max(0, Math.min(edge, fixed - min));
  return [low, Math.max(fixed, low + min)];
}

/**
 * Move one side or corner of a box.
 * @param {number[]} bbox - `[x, y, w, h]` before the drag.
 * @param {string} handle - one of `HANDLES`.
 * @param {number} dx - horizontal move, relative.
 * @param {number} dy - vertical move, relative.
 * @param {number} minW - the smallest width, relative.
 * @param {number} minH - the smallest height, relative.
 * @returns {number[]} the new box; a side dragged past the opposite one flips the box (it follows the pointer, as in
 *   CVAT) and the box never gets under the minimum size.
 */
export function resizeBox([x, y, w, h], handle, dx, dy, minW, minH) {
  let [left, right] = [x, x + w];
  let [top, bottom] = [y, y + h];
  if (handle.includes("w")) {
    [left, right] = spanEdges(right, x + dx, minW);
  } else if (handle.includes("e")) {
    [left, right] = spanEdges(left, x + w + dx, minW);
  }
  if (handle.includes("n")) {
    [top, bottom] = spanEdges(bottom, y + dy, minH);
  } else if (handle.includes("s")) {
    [top, bottom] = spanEdges(top, y + h + dy, minH);
  }
  return [left, top, right - left, bottom - top];
}

/**
 * Create the editor.
 * @param {Object} options - how it works.
 * @param {HTMLElement} options.host - the `labels` layer of the canvas.
 * @param {Function} options.onCommit - called with the whole new list of boxes and the kind of change
 *   (`add`, `move`, `resize`, `delete`, `class`).
 * @param {Function} options.onSelect - called with the id of the selected box, or null.
 * @param {Function} options.onHover - called with the id of the box under the pointer, or null.
 * @param {Function} options.currentClass - gives the class a new box takes (`{id, name, color}`), or null.
 * @param {Function} options.classOf - gives the class of an id (`{id, name, color}`), or undefined.
 * @param {Function} options.digitOf - gives the shortcut digit (1 to 9) of a class id, or null.
 * @param {Function} [options.suggestionAt] - tells whether a suggested box that waits for an answer is under a point
 *   (relative `{x, y}`); the Box tool then hands the click to `pickSuggestion`.
 * @param {Function} [options.pickSuggestion] - selects the suggested box a click at a point takes.
 * @returns {Object} the editor: `setImage`, `setBoxes`, `boxes`, `select`, `selected`, `setHover`, `setTool`,
 *   `tool`, `setZoom`, `setFill`, `setPeek`, `nudge`, `resizeBy`, `addAtCentre`, `deleteSelected`, `deleteAll`, `setVisibility`, `duplicate`,
 *   `deleteBox`, `setClassOfSelected`, `cancel`, `walk`, `describe`, `sizeText` and `render`.
 */
export function createBoxEditor({ host, onCommit, onSelect, onHover, currentClass, classOf, digitOf, suggestionAt = () => false, pickSuggestion = () => undefined }) {
  let boxes = [];
  let hiddenIds = new Set();
  let isolatedClass = null;
  let size = { width: 1, height: 1 };
  let selectedId = null;
  let hoverId = null;
  let tool = "select";
  let gesture = null;
  /** The first corner of a box drawn with two clicks (the way to draw without dragging), or null. */
  let corner = null;
  /** The ids of the fingers on the screen: a second one is a pinch, never a stroke. */
  const fingers = new Set();
  let taken = new Set();
  const shapes = el("div", { class: "box-shapes" });
  const draft = el("div", { class: "box-draft", hidden: true });
  const readout = el("div", { class: "box-readout", hidden: true, "aria-hidden": "true" });
  const marker = el("div", { class: "box-corner", hidden: true, "aria-hidden": "true" });
  const surface = el("div", { class: "box-surface", "data-tool": tool }, shapes, draft, marker, readout);
  host.append(surface);

  const minW = () => Math.min(1, MIN_IMAGE_PX / size.width);
  const minH = () => Math.min(1, MIN_IMAGE_PX / size.height);

  /**
   * Turn a pointer position into relative image coordinates.
   * @param {PointerEvent} event - the event.
   * @returns {{x: number, y: number, rect: DOMRect}} the point (may be outside 0..1) and the frame on screen.
   */
  function toImage(event) {
    const rect = surface.getBoundingClientRect();
    return { x: (event.clientX - rect.left) / rect.width, y: (event.clientY - rect.top) / rect.height, rect };
  }

  /**
   * Place an element over a relative box.
   * @param {HTMLElement} node - the element.
   * @param {number[]} bbox - `[x, y, w, h]`.
   */
  function place(node, [x, y, w, h]) {
    node.style.left = `${x * 100}%`;
    node.style.top = `${y * 100}%`;
    node.style.width = `${w * 100}%`;
    node.style.height = `${h * 100}%`;
  }

  /**
   * Say what a box is, for a screen reader, a tooltip and the Shapes list.
   * @param {{class_id: string, bbox: number[], source: string}} box - the box.
   * @returns {string} for example "Box, class Scratch, set by you, 142 by 96 pixels".
   */
  function describe(box) {
    const item = classOf(box.class_id);
    return t("ui.boxes.describe", {
      name: item ? item.name : box.class_id,
      source: t(`ui.label.source.${box.source ?? "human"}`),
      width: formatNumber(Math.round(box.bbox[2] * size.width)),
      height: formatNumber(Math.round(box.bbox[3] * size.height)),
    });
  }

  /**
   * Give the size of a box in pixels of the image.
   * @param {{bbox: number[]}} box - the box.
   * @returns {string} for example "142 × 96 px".
   */
  function sizeText(box) {
    return t("ui.boxes.size", { width: formatNumber(Math.round(box.bbox[2] * size.width)), height: formatNumber(Math.round(box.bbox[3] * size.height)) });
  }

  /**
   * Build the chip of a box: shortcut digit, class name and source icon, in the class colour.
   * @param {Object} box - the box.
   * @param {{id: string, name: string, color: string}|undefined} item - its class.
   * @returns {HTMLElement} the chip.
   */
  function chip(box, item) {
    const digit = item ? digitOf(item.id) : null;
    const color = item ? item.color : "#808080";
    return el(
      "span",
      { class: "box-chip", style: `--c: ${color}; --on-c: ${onColor(color)}`, title: item ? item.name : box.class_id },
      digit === null ? null : el("span", { class: "box-chip-digit", text: String(digit) }),
      el("span", { class: "box-chip-name", text: item ? item.name : box.class_id }),
      el("span", { class: "box-chip-source" }, icon(box.source === "human" ? "person" : box.source === "corrected" ? "edit" : "check")),
    );
  }

  /**
   * Show the first corner of a box drawn with two taps (or hide the mark).
   * @param {{x: number, y: number}|null} at - the corner, relative, or null.
   */
  function showCorner(at) {
    marker.hidden = at === null;
    if (at !== null) {
      marker.style.left = `${at.x * 100}%`;
      marker.style.top = `${at.y * 100}%`;
    }
  }

  /**
   * Stop the stroke a finger started, because a second finger landed: nothing is committed.
   */
  function dropStroke() {
    if (gesture === null) {
      return;
    }
    const was = gesture;
    gesture = null;
    draft.hidden = true;
    readout.hidden = true;
    if (was.node) {
      place(was.node, was.origin);
    }
  }

  /**
   * Draw every box again (after a change of the list, the selection, the hover or the zoom).
   */
  function render() {
    const rect = surface.getBoundingClientRect();
    const nodes = drawOrder(boxes.filter((box) => !hiddenIds.has(box.id))).map((box) => {
      const item = classOf(box.class_id);
      const selected = box.id === selectedId;
      const hovered = box.id === hoverId;
      const node = el("div", {
        class: "box-shape",
        "data-box": box.id,
        role: "img",
        "aria-label": describe(box),
        style: `--c: ${item ? item.color : "#808080"}`,
      });
      node.classList.toggle("is-selected", selected);
      node.classList.toggle("is-hovered", hovered);
      const apart = isolatedClass !== null && box.class_id !== isolatedClass;
      node.classList.toggle("is-dimmed", (hoverId !== null && !hovered && !selected) || (apart && !selected && !hovered));
      place(node, box.bbox);
      const screenW = box.bbox[2] * rect.width;
      const screenH = box.bbox[3] * rect.height;
      const small = screenW < CHIP_MIN_WIDTH || screenH < CHIP_MIN_HEIGHT;
      if (!small || selected || hovered) {
        const label = chip(box, item);
        label.classList.toggle("is-inside", box.bbox[1] * rect.height < CHIP_ROOM + (selected ? RING_ROOM : 0));
        label.classList.toggle("is-short", !small && !selected && !hovered && screenW < 2 * CHIP_MIN_WIDTH);
        if (!small && !selected && !hovered) {
          label.style.maxWidth = `${Math.max(screenW, CHIP_MIN_WIDTH)}px`;
        }
        node.append(label);
      }
      if (selected && tool === "select") {
        node.append(...handlesFor(screenW, screenH, window.matchMedia(COARSE).matches).map((handle) => el("span", { class: "box-handle", "data-handle": handle, "aria-hidden": "true" })));
      }
      return node;
    });
    shapes.replaceChildren(...nodes);
    surface.classList.toggle("is-dense", boxes.length >= DENSE_FROM);
    hideCoveringChips(nodes);
    keepChipsInside(surface, ".box-chip");
  }

  /**
   * Hide the chip of every box that is neither selected nor hovered when the chip would cover another box. The
   * boxes keep their size (small boxes are real objects); only the tag steps aside.
   * @param {HTMLElement[]} nodes - the box elements just drawn.
   */
  function hideCoveringChips(nodes) {
    const rects = nodes.map((node) => node.getBoundingClientRect());
    nodes.forEach((node, index) => {
      const label = node.querySelector(":scope > .box-chip");
      if (!label || node.classList.contains("is-selected") || node.classList.contains("is-hovered")) {
        return;
      }
      const c = label.getBoundingClientRect();
      const covers = rects.some((r, other) => other !== index && c.left < r.right && c.right > r.left && c.top < r.bottom && c.bottom > r.top);
      label.classList.toggle("is-covering", covers);
    });
  }

  /**
   * Hand a new list to the screen and draw it.
   * @param {Object[]} next - the boxes.
   * @param {string} kind - what changed.
   */
  function commit(next, kind) {
    boxes = next;
    for (const box of next) {
      taken.add(box.id);
    }
    render();
    onCommit(next.map((box) => ({ ...box, bbox: [...box.bbox] })), kind);
  }

  /**
   * Select a box (or none) and tell the screen.
   * @param {string|null} id - the box id.
   */
  function select(id) {
    selectedId = boxes.some((box) => box.id === id) ? id : null;
    render();
    onSelect(selectedId);
  }

  /**
   * Show the size of the box being drawn next to it, in image pixels.
   * @param {number[]} bbox - the box.
   */
  function showReadout(bbox) {
    readout.hidden = false;
    readout.textContent = sizeText({ bbox });
    readout.style.left = `${(bbox[0] + bbox[2]) * 100}%`;
    readout.style.top = `${(bbox[1] + bbox[3]) * 100}%`;
  }

  /**
   * Give the box between two points, inside the image.
   * @param {{x: number, y: number}} a - a corner.
   * @param {{x: number, y: number}} b - the opposite corner.
   * @returns {number[]} `[x, y, w, h]`.
   */
  function spanned(a, b) {
    const left = Math.max(0, Math.min(a.x, b.x));
    const top = Math.max(0, Math.min(a.y, b.y));
    const right = Math.min(1, Math.max(a.x, b.x));
    const bottom = Math.min(1, Math.max(a.y, b.y));
    return [left, top, Math.max(0, right - left), Math.max(0, bottom - top)];
  }

  /**
   * Add a box of the current class and select it.
   * @param {number[]} bbox - the box.
   */
  function add(bbox) {
    const item = currentClass();
    if (!item) {
      return;
    }
    const box = { id: nextBoxId(taken), class_id: item.id, bbox: clampBox(bbox, minW(), minH()), source: "human" };
    selectedId = box.id;
    commit([...boxes, box], "add");
    onSelect(selectedId);
  }

  surface.addEventListener("pointerdown", (event) => {
    if (event.button !== 0 || tool === "pan") {
      return;
    }
    if (event.pointerType === "touch") {
      if (event.isPrimary) {
        fingers.clear();
      }
      fingers.add(event.pointerId);
      if (fingers.size > 1) {
        dropStroke();  // two fingers pinch and pan: the canvas takes both, the box stays as it was
        return;
      }
    }
    const at = toImage(event);
    const touch = event.pointerType === "touch";
    const frame = shapes.querySelector(".box-shape.is-selected")?.getBoundingClientRect();
    const handle = touch ? (frame ? pickHandle(frame, event.clientX, event.clientY) : null) : event.target.closest?.("[data-handle]")?.dataset.handle;
    // the box is found by geometry, not by the element on top, so a box inside another one can be reached
    const reachable = boxes.filter((box) => !hiddenIds.has(box.id));
    if (tool === "box") {
      event.stopPropagation();
      surface.setPointerCapture(event.pointerId);
      // the boxes take no pointer with this tool, so the ones under a click are found by geometry (issue #646)
      gesture = { kind: "draw", start: corner ?? at, down: at, touch, startX: event.clientX, startY: event.clientY, bbox: corner === null ? null : spanned(corner, at), under: boxesUnder(reachable, at), before: selectedId };
      return;
    }
    const under = event.target.closest?.("[data-box]") ? boxesUnder(reachable, at) : [];
    const picked = pressTarget(under, selectedId);
    if (handle && selectedId !== null) {
      event.stopPropagation();
      surface.setPointerCapture(event.pointerId);
      const box = boxes.find((item) => item.id === selectedId);
      gesture = { kind: "resize", handle, touch, start: at, startX: event.clientX, startY: event.clientY, origin: [...box.bbox], bbox: [...box.bbox], node: shapes.querySelector(`[data-box="${CSS.escape(box.id)}"]`) };
      return;
    }
    if (picked !== null) {
      event.stopPropagation();
      surface.setPointerCapture(event.pointerId);
      const before = selectedId;
      if (picked !== selectedId) {
        select(picked);
      }
      const box = boxes.find((item) => item.id === picked);
      gesture = { kind: "move", under, before, touch, start: at, startX: event.clientX, startY: event.clientY, origin: [...box.bbox], bbox: [...box.bbox], node: shapes.querySelector(`[data-box="${CSS.escape(box.id)}"]`) };
      return;
    }
    if (selectedId !== null) {
      select(null);  // a click on empty space deselects; the canvas may still pan when zoomed
    }
  });
  surface.addEventListener("pointermove", (event) => {
    if (gesture === null && corner !== null && event.pointerType !== "touch") {
      gesture = { kind: "draw", start: corner, startX: event.clientX, startY: event.clientY, bbox: null, rubber: true };
    }
    if (gesture === null) {
      if (event.pointerType === "touch") {
        return;  // a finger does not hover
      }
      const node = event.target.closest?.("[data-box]");
      const id = node ? node.dataset.box : null;
      if (id !== hoverId && tool !== "box") {
        hoverId = id;
        render();
        onHover(id);
      }
      return;
    }
    const at = toImage(event);
    if (gesture.touch && gesture.kind === "draw" && corner !== null && Math.hypot(event.clientX - gesture.startX, event.clientY - gesture.startY) >= TAP_TOUCH_PX) {
      gesture.start = gesture.down;  // a drag after a stray tap draws from where the finger went down
      corner = null;
      showCorner(null);
    }
    const dx = at.x - gesture.start.x;
    const dy = at.y - gesture.start.y;
    if (gesture.kind === "draw") {
      gesture.bbox = spanned(gesture.start, at);
      draft.hidden = false;
      draft.style.setProperty("--c", currentClass()?.color ?? "#808080");
      place(draft, gesture.bbox);
      showReadout(gesture.bbox);
    } else if (gesture.kind === "move") {
      const [, , w, h] = gesture.origin;
      gesture.bbox = [Math.min(1 - w, Math.max(0, gesture.origin[0] + dx)), Math.min(1 - h, Math.max(0, gesture.origin[1] + dy)), w, h];
      place(gesture.node, gesture.bbox);
    } else {
      gesture.bbox = resizeBox(gesture.origin, gesture.handle, dx, dy, minW(), minH());
      place(gesture.node, gesture.bbox);
      showReadout(gesture.bbox);
    }
  });
  const finish = (event) => {
    fingers.delete(event.pointerId);
    if (gesture === null) {
      return;
    }
    const done = gesture;
    gesture = null;
    draft.hidden = true;
    readout.hidden = true;
    const moved = Math.hypot(event.clientX - done.startX, event.clientY - done.startY) >= (done.touch ? TAP_TOUCH_PX : CLICK_PX);
    if (done.kind === "draw" && event.type !== "pointercancel" && !moved) {
      const click = boxToolClick({ corner: corner !== null, suggestion: corner === null && suggestionAt(done.down), box: (done.under ?? []).length > 0 });
      if (click === "suggestion") {
        pickSuggestion(done.down);  // a click on a suggestion selects it, as with the Select tool
        return;
      }
      if (click === "box") {
        select(clickTarget(done.under, done.before));  // a repeated click goes on to the next box under the pointer
        return;
      }
      if (click === "corner") {
        corner = done.start;  // a click on empty space: the first corner of a box drawn with two clicks
        showCorner(corner);
        return;
      }
      corner = null;  // the second click closes the box from the first corner, wherever it lands
      showCorner(null);
      if (done.bbox !== null && done.bbox[2] * size.width >= 1 && done.bbox[3] * size.height >= 1) {
        add(done.bbox);
      }
      return;
    }
    corner = null;
    showCorner(null);
    if (event.type !== "pointercancel" && !moved && done.kind === "move") {
      const next = clickTarget(done.under, done.before);
      if (next !== null && next !== selectedId) {
        select(next);  // a click on the selected box goes on to the next box under the pointer
        return;
      }
    }
    if (event.type === "pointercancel" || !moved || done.bbox === null) {
      render();
      return;
    }
    if (done.kind === "draw") {
      if (done.bbox[2] * size.width >= 1 && done.bbox[3] * size.height >= 1) {
        add(done.bbox);
      }
      return;
    }
    const kind = done.kind;
    commit(boxes.map((box) => (box.id === selectedId ? { ...box, bbox: done.bbox } : box)), kind);
  };
  surface.addEventListener("pointerup", finish);
  surface.addEventListener("pointercancel", finish);
  surface.addEventListener("pointerleave", () => {
    if (gesture === null && hoverId !== null) {
      hoverId = null;
      render();
      onHover(null);
    }
  });
  surface.addEventListener("dblclick", (event) => {
    if (tool === "box") {
      event.stopPropagation();  // a double click while drawing never zooms
    }
  });

  return {
    /**
     * Give the editor the size of the image on screen (in pixels of the original).
     * @param {number} width - the width.
     * @param {number} height - the height.
     */
    setImage(width, height) {
      size = { width: Math.max(1, width), height: Math.max(1, height) };
    },
    /**
     * Show the boxes of an image (after loading it, an undo or a redo); the selection stays when its box does.
     * @param {Object[]} next - the boxes `{id, class_id, bbox, source}`.
     * @param {Iterable<string>} [seen] - ids used before on this image (new ids never take them again).
     */
    setBoxes(next, seen = []) {
      boxes = next.map((box) => ({ ...box, bbox: [...box.bbox] }));
      taken = new Set([...seen, ...boxes.map((box) => box.id)]);
      if (!boxes.some((box) => box.id === selectedId)) {
        selectedId = null;
      }
      gesture = null;
      draft.hidden = true;
      render();
    },
    boxes: () => boxes.map((box) => ({ ...box, bbox: [...box.bbox] })),
    select,
    selected: () => boxes.find((box) => box.id === selectedId) ?? null,
    /**
     * Highlight a box (the Shapes list hovers it) and dim the others.
     * @param {string|null} id - the box id, or null.
     */
    setHover(id) {
      hoverId = id;
      render();
    },
    /**
     * Change the tool.
     * @param {"select"|"box"|"pan"} next - the tool.
     */
    setTool(next) {
      tool = next;
      corner = null;
      showCorner(null);
      gesture = null;
      draft.hidden = true;
      surface.dataset.tool = next;
      render();
    },
    tool: () => tool,
    /**
     * Keep the lines a constant number of screen pixels.
     * @param {number} zoom - the zoom of the canvas (1 is "fit").
     */
    setZoom(zoom) {
      host.style.setProperty("--zoom", String(zoom));
      render();
    },
    /**
     * Set the fill of the boxes.
     * @param {number} percent - 0 to 100.
     */
    setFill(percent) {
      host.style.setProperty("--box-fill", String(percent));
    },
    /**
     * Hide every overlay while H is held, to see the raw pixels.
     * @param {boolean} on - true to hide.
     */
    setPeek(on) {
      host.classList.toggle("is-peek", on);
    },
    /**
     * Move the selected box by some pixels of the image (arrow keys).
     * @param {number} dx - pixels to the right.
     * @param {number} dy - pixels down.
     * @returns {boolean} true when a box moved.
     */
    nudge(dx, dy) {
      const box = boxes.find((item) => item.id === selectedId);
      if (!box) {
        return false;
      }
      const [x, y, w, h] = box.bbox;
      const bbox = [Math.min(1 - w, Math.max(0, x + dx / size.width)), Math.min(1 - h, Math.max(0, y + dy / size.height)), w, h];
      commit(boxes.map((item) => (item.id === box.id ? { ...item, bbox } : item)), "move");
      return true;
    },
    /**
     * Grow or shrink the selected box from its bottom-right corner (Ctrl and the arrow keys).
     * @param {number} dw - pixels wider.
     * @param {number} dh - pixels taller.
     * @returns {boolean} true when a box changed.
     */
    resizeBy(dw, dh) {
      const box = boxes.find((item) => item.id === selectedId);
      if (!box) {
        return false;
      }
      const bbox = resizeBox(box.bbox, "se", dw / size.width, dh / size.height, minW(), minH());
      commit(boxes.map((item) => (item.id === box.id ? { ...item, bbox } : item)), "resize");
      return true;
    },
    /**
     * Add a box of the current class in the middle of what is on screen (the keyboard way to draw).
     * @param {{x: number, y: number, w: number, h: number}} view - the visible part of the image, relative.
     */
    addAtCentre(view) {
      const w = Math.max(minW(), view.w * NEW_BOX_SHARE);
      const h = Math.max(minH(), view.h * NEW_BOX_SHARE);
      add([view.x + (view.w - w) / 2, view.y + (view.h - h) / 2, w, h]);
    },
    /**
     * Delete the selected box.
     * @returns {boolean} true when a box was deleted.
     */
    deleteSelected() {
      if (selectedId === null) {
        return false;
      }
      const id = selectedId;
      selectedId = null;
      commit(boxes.filter((box) => box.id !== id), "delete");
      onSelect(null);
      return true;
    },
    /**
     * Hide boxes (the eye of the Shapes list: not drawn, not hit-tested) and dim the boxes of the other classes.
     * @param {Set<string>} ids - the ids of the boxes to hide.
     * @param {string|null} classId - the class shown alone (the others are dimmed), or null.
     */
    setVisibility(ids, classId) {
      hiddenIds = ids;
      isolatedClass = classId;
      render();
    },
    /**
     * Add a copy of a box, a little to the right and down, and select it.
     * @param {string} id - the id of the box to copy.
     * @returns {boolean} true when the box was copied.
     */
    duplicate(id) {
      const box = boxes.find((item) => item.id === id);
      if (!box) {
        return false;
      }
      const [x, y, w, h] = box.bbox;
      const bbox = clampBox([Math.min(x + DUPLICATE_SHIFT, 1 - w), Math.min(y + DUPLICATE_SHIFT, 1 - h), w, h], minW(), minH());
      const copy = { ...box, id: nextBoxId(taken), bbox, source: "human" };
      selectedId = copy.id;
      commit([...boxes, copy], "add");
      onSelect(copy.id);
      return true;
    },
    /**
     * Delete every box of the image (one undoable change).
     * @returns {boolean} true when there was a box to delete.
     */
    deleteAll() {
      if (boxes.length === 0) {
        return false;
      }
      selectedId = null;
      onSelect(null);
      commit([], "delete");
      return true;
    },
    /**
     * Delete one box (the Shapes list).
     * @param {string} id - the box id.
     */
    deleteBox(id) {
      if (selectedId === id) {
        selectedId = null;
        onSelect(null);
      }
      commit(boxes.filter((box) => box.id !== id), "delete");
    },
    /**
     * Give the selected box another class.
     * @param {string} classId - the class id.
     * @returns {boolean} true when a box changed.
     */
    setClassOfSelected(classId) {
      const box = boxes.find((item) => item.id === selectedId);
      if (!box || box.class_id === classId) {
        return false;
      }
      commit(boxes.map((item) => (item.id === box.id ? { ...item, class_id: classId } : item)), "class");
      return true;
    },
    /**
     * Stop a drag that is running (Esc).
     * @returns {boolean} true when there was one.
     */
    cancel() {
      if (gesture === null && corner === null) {
        return false;
      }
      gesture = null;
      corner = null;
      showCorner(null);
      draft.hidden = true;
      readout.hidden = true;
      render();
      return true;
    },
    /**
     * Select the next or the previous box (Tab and Shift+Tab).
     * @param {number} step - 1 or -1.
     * @returns {Object|null} the box now selected.
     */
    walk(step) {
      if (boxes.length === 0) {
        return null;
      }
      const index = boxes.findIndex((box) => box.id === selectedId);
      const next = index === -1 ? (step > 0 ? 0 : boxes.length - 1) : (index + step + boxes.length) % boxes.length;
      select(boxes[next].id);
      return boxes[next];
    },
    describe,
    sizeText,
    render,
  };
}
