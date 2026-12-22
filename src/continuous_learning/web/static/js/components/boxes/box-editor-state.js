/**
 * The state of the box editor: one object, built once by `createEditorState`, that every module of the editor reads and writes, the constants they share and the small questions asked of it.
 * @module components/boxes/box-editor-state
 */

import { el } from "../../shell/dom.js";

export const COARSE = "(pointer: coarse), (max-width: 767px)";
export const CHIP_MIN_WIDTH = 48;
export const CHIP_ROOM = 19;  // 16 px of tag on the 3 px outline of a selected box; with less room it sits inside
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
    /** The box with the handles (the last one chosen), or null. */
    selectedId: null,
    /** The ids of every selected box: `selectedId` and the ones added with Shift or Ctrl. */
    group: new Set(),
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
