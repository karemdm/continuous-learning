/**
 * The box editor of the Label workspace (docs/UX.md 4.1): it draws the boxes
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
 * goes on to the next box under the pointer. Shift or Ctrl and a click add a box to the selection or take it out
 * (with either tool), Shift and a drag on empty space adds the boxes whole inside the area, and Ctrl+A selects
 * every box: several selected boxes are dragged, nudged, deleted and given a
 * class together, each time as one change, and show no handles. Every finished change is handed to `onCommit` with the whole new list (the screen
 * keeps the undo history and saves); while dragging only the moved element is restyled, so 100 boxes stay smooth.
 * @module components/boxes/box-editor
 */

import { EDITOR_API } from "./box-editor-api.js";
import { wirePointer } from "./box-editor-pointer.js";
import { createEditorState } from "./box-editor-state.js";

export {
  DENSE_BOXES_FROM,
  HANDLES,
  OPACITY_STEPS,
  TAP_TOUCH_PX,
  TOUCH_HIT_PX,
  clampBox,
  nextBoxId,
  nextOpacity,
  pickHandle,
  resizeBox,
} from "./box-geometry.js";

/**
 * Bind the functions of the editor to one state: each call of the returned object gives the state as its first argument.
 * @param {Object} s - the state of the editor (`createEditorState`).
 * @param {Object<string, Function>} table - functions that take the state first.
 * @returns {Object} the same names, with the state bound.
 */
function bind(s, table) {
  return Object.fromEntries(Object.entries(table).map(([name, fn]) => [name, (...args) => fn(s, ...args)]));
}

/**
 * Create the editor.
 * @param {Object} options - how it works.
 * @param {HTMLElement} options.host - the `labels` layer of the canvas.
 * @param {Function} options.onCommit - called with the whole new list of boxes and the kind of change
 *   (`add`, `move`, `resize`, `delete`, `class`).
 * @param {Function} options.onSelect - called with the id of the selected box (null when none or several are
 *   selected) and the ids of every selected box.
 * @param {Function} options.onHover - called with the id of the box under the pointer, or null.
 * @param {Function} options.currentClass - gives the class a new box takes (`{id, name, color}`), or null.
 * @param {Function} options.classOf - gives the class of an id (`{id, name, color}`), or undefined.
 * @param {Function} options.digitOf - gives the shortcut digit (1 to 9) of a class id, or null.
 * @param {Function} [options.suggestionAt] - tells whether a suggested box that waits for an answer is under a point
 *   (relative `{x, y}`); the Box tool then hands the click to `pickSuggestion`.
 * @param {Function} [options.pickSuggestion] - selects the suggested box a click at a point takes.
 * @returns {Object} the editor: `setImage`, `setBoxes`, `boxes`, `select`, `selected`, `selectedIds`, `toggle`,
 *   `extendTo`, `selectAll`, `setHover`, `setTool`,
 *   `tool`, `setZoom`, `setFill`, `setPeek`, `nudge`, `resizeBy`, `addAtCentre`, `deleteSelected`, `deleteAll`, `setVisibility`, `duplicate`,
 *   `deleteBox`, `setClassOfSelected`, `setFlag`, `setTrack`, `confirmFilled`, `cancel`, `walk`, `describe`, `sizeText` and `render`.
 */
export function createBoxEditor({ host, onCommit, onSelect, onHover, currentClass, classOf, digitOf, suggestionAt = () => false, pickSuggestion = () => undefined }) {
  const s = createEditorState({ host, onCommit, onSelect, onHover, currentClass, classOf, digitOf, suggestionAt, pickSuggestion });
  host.append(s.surface);
  wirePointer(s);
  return bind(s, EDITOR_API);
}
