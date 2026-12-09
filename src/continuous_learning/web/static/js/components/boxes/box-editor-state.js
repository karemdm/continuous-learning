/**
 * The state of the box editor: one object, built once by `createEditorState`, that every module of the editor reads and writes, the constants they share and the small questions asked of it.
 * @module components/boxes/box-editor-state
 */

import { el } from "../../shell/dom.js";

export const CLICK_PX = 4;
export const COARSE = "(pointer: coarse), (max-width: 767px)";
const MIN_IMAGE_PX = 6;
export const CHIP_MIN_WIDTH = 48;
export const CHIP_MIN_HEIGHT = 24;
export const CHIP_ROOM = 22;
export const RING_ROOM = 13;  // the chip of the selected box sits above its ring
export const NEW_BOX_SHARE = 0.2;
export const DUPLICATE_SHIFT = 0.02;  // a copy sits 2 % of the image right and down, so it does not hide the original

/**
 * Make the state of the box editor: what it was given and what it keeps (the boxes of the image, the selection, the
 * tool, the drag that runs) with the elements it draws in the layer.
 * @param {Object} options - what `createBoxEditor` was given: `host`, `onCommit`, `onSelect`, `onHover`, `currentClass`,
 *   `classOf`, `digitOf`, `suggestionAt` and `pickSuggestion`.
 * @returns {Object} the state.
 */
export function createEditorState({ host, onCommit, onSelect, onHover, currentClass, classOf, digitOf, suggestionAt, pickSuggestion }) {
  const shapes = el("div", { class: "box-shapes" });
  const draft = el("div", { class: "box-draft", hidden: true });
  const readout = el("div", { class: "box-readout", hidden: true, "aria-hidden": "true" });
  const marker = el("div", { class: "box-corner", hidden: true, "aria-hidden": "true" });
  return {
    host,
    onCommit,
    onSelect,
    onHover,
    currentClass,
    classOf,
    digitOf,
    suggestionAt,
    pickSuggestion,
    boxes: [],
    hiddenIds: new Set(),
    isolatedClass: null,
    size: { width: 1, height: 1 },
    selectedId: null,
    hoverId: null,
    tool: "select",
    gesture: null,
    /** The first corner of a box drawn with two clicks (the way to draw without dragging), or null. */
    corner: null,
    /** The ids of the fingers on the screen: a second one is a pinch, never a stroke. */
    fingers: new Set(),
    taken: new Set(),
    shapes,
    draft,
    readout,
    marker,
    surface: el("div", { class: "box-surface", "data-tool": "select" }, shapes, draft, marker, readout),
  };
}

/**
 * Give the smallest width of a box, relative to the image on screen.
 * @param {Object} s - the state of the editor (`createEditorState`).
 * @returns {number} the width.
 */
export function minW(s) {
  return Math.min(1, MIN_IMAGE_PX / s.size.width);
}

/**
 * Give the smallest height of a box, relative to the image on screen.
 * @param {Object} s - the state of the editor (`createEditorState`).
 * @returns {number} the height.
 */
export function minH(s) {
  return Math.min(1, MIN_IMAGE_PX / s.size.height);
}

/**
 * Turn a pointer position into relative image coordinates.
 * @param {Object} s - the state of the editor (`createEditorState`).
 * @param {PointerEvent} event - the event.
 * @returns {{x: number, y: number, rect: DOMRect}} the point (may be outside 0..1) and the frame on screen.
 */
export function toImage(s, event) {
  const rect = s.surface.getBoundingClientRect();
  return { x: (event.clientX - rect.left) / rect.width, y: (event.clientY - rect.top) / rect.height, rect };
}

/**
 * Place an element over a relative box.
 * @param {HTMLElement} node - the element.
 * @param {number[]} bbox - `[x, y, w, h]`.
 */
export function place(node, [x, y, w, h]) {
  node.style.left = `${x * 100}%`;
  node.style.top = `${y * 100}%`;
  node.style.width = `${w * 100}%`;
  node.style.height = `${h * 100}%`;
}

/**
 * Give the box between two points, inside the image.
 * @param {{x: number, y: number}} a - a corner.
 * @param {{x: number, y: number}} b - the opposite corner.
 * @returns {number[]} `[x, y, w, h]`.
 */
export function spanned(a, b) {
  const left = Math.max(0, Math.min(a.x, b.x));
  const top = Math.max(0, Math.min(a.y, b.y));
  const right = Math.min(1, Math.max(a.x, b.x));
  const bottom = Math.min(1, Math.max(a.y, b.y));
  return [left, top, Math.max(0, right - left), Math.max(0, bottom - top)];
}
