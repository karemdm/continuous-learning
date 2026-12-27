/**
 * The polygon editor of the Label workspace for the segmentation types (docs/UX.md 4.1). It has the interface of the box editor (`boxes/box-editor.js`), so the screen of boxes
 * (`boxes/box-screen.js`) drives it the same way: one list of shapes per image, every finished change handed to `onCommit`
 * with the whole new list, the undo history and the saves kept by the screen.
 *
 * Shapes are drawn in an SVG over the image (in pixels of the image, so zoom and pan move them with it); every line
 * is a constant number of screen pixels (`--u` is one screen pixel in pixels of the image). A polygon is its class
 * colour at the fill of the layer (`O`), outlined by a 3 px class line between a black and a white line; the
 * selected one adds a 2 px `--selected-on-canvas` ring in the same black and white sandwich outside it, and its
 * holes get the two-tone hatch `--hatch-hole`. A mask (painted with the brush or imported) is its pixels in the class
 * colour on the canvas layer below the SVG (`mask-layer.js`); it is hit by its pixels, and the selected one gets the
 * same ring around its box. The brush and the eraser (`mask-brush.js`) paint the masks; click-to-segment
 * (`mask-sam.js`) makes them from clicks and a box.
 *
 * Tools: `polygon` (a click adds a vertex; the first vertex, Enter or a double click closes, Backspace removes the
 * last vertex, Esc cancels; the polygon just closed stays selected with its handles), `select` (a click selects the
 * smallest shape under the pointer, a repeated click or Alt+click goes to the next one under it, a drag moves the
 * polygon) and `pan`. On the selected polygon a vertex is dragged by its 12 px handle (24 px hit area, 44 px on touch),
 * Shift+click picks more vertices, and a click on the hollow handle of an edge adds a vertex there. With `Cut` (`M`)
 * the next polygon becomes a hole of the selected one. A new vertex snaps to a vertex of another shape within 8 px
 * (16 px on touch), or to an edge with "Snap to edges"; Ctrl suspends snapping. Vertices stay on the image. With
 * `brush` and `eraser` the brush takes the pointer. Shift or Ctrl and a click on a shape and Shift and a drag on
 * empty space (Select tool), a range of the Shapes list and Ctrl+A select several shapes (`polygon-group.js`): a drag, the arrows, Delete and the class keys
 * then act on all of them as one change, and no vertex is shown.
 * @module components/shapes/polygon-editor
 */

import { masksApi } from "./mask-api.js";
import { drawApi, editApi, pointsApi, shapesApi, toolsApi } from "./polygon-api.js";
import { buildHud, buildPolygonOptions, buildSurface, buildTools, wireOptions } from "./polygon-dom.js";
import { refresh } from "./polygon-edit.js";
import { listenPointer } from "./polygon-pointer.js";
import { createState } from "./polygon-state.js";

/**
 * Create the editor.
 * @param {Object} options - how it works.
 * @param {HTMLElement} options.host - the `labels` layer of the canvas.
 * @param {Function} options.onCommit - called with the whole new list of shapes and the kind of change (`add`, `move`,
 *   `point`, `hole`, `delete`, `class`).
 * @param {Function} options.onSelect - called with the id of the selected shape (null when none or several are
 *   selected) and the ids of every selected shape.
 * @param {Function} options.onHover - called with the id of the shape under the pointer, or null.
 * @param {Function} options.currentClass - gives the class a new polygon takes (`{id, name, color}`), or null.
 * @param {Function} options.classOf - gives the class of an id (`{id, name, color}`), or undefined.
 * @param {Function} options.digitOf - gives the shortcut digit (1 to 9) of a class id, or null.
 * @param {Function} options.maskUrl - gives the address of the PNG of a mask from its id.
 * @param {Function} [options.announce] - says a sentence to a screen reader.
 * @param {Object|null} [options.segment=null] - the calls of click-to-segment to the server (`mask-sam.js`), or null.
 * @param {Function} [options.hasRegion] - tells whether the image has a suggested region (click-to-segment offers it).
 * @param {Function} [options.useRegion] - accepts the suggested region and moves to the brush.
 * @param {Function} [options.hasGuesses] - tells whether suggestions of the image wait for an answer (the eraser
 *   never changes them).
 * @param {Function} [options.onNextReady] - called with true when the next image is encoded, false when it is not.
 * @param {Function} [options.onMaskRead] - called when the pixels of a stored mask are read (its row can count its pieces).
 * @returns {Object} the editor, with the methods of the box editor (`setImage`, `setBoxes`, `boxes`, `select`,
 *   `selected`, `selectedIds`, `toggle`, `extendTo`, `selectAll`, `setHover`, `setTool`, `tool`, `setZoom`, `setFill`, `setPeek`, `nudge`, `resizeBy`, `addAtCentre`,
 *   `deleteSelected`, `deleteAll`, `setVisibility`, `duplicate`, `deleteBox`, `setClassOfSelected`, `setFlag`, `cancel`, `walk`,
 *   `describe`, `sizeText`, `detailText`, `render`), the ones of polygons (`drawing`, `closeDraft`, `removeLastPoint`,
 *   `walkPoint`, `insertPoint`, `pickedPoints`, `mode`, `setMode`, `toggleMode`, `refresh`), the ones of masks
 *   (`brush`, the brush and the eraser, `sam`, click-to-segment, `segmentImage`, and `maskPng`, the pixels a save sends, and `readMask`, the pixels of a stored mask of another image), plus `hud` (the zone of the hint and
 *   its buttons) and `options`, the elements the screen places.
 */
export function createPolygonEditor(options) {
  const s = createState(options);
  buildSurface(s);
  buildHud(s);
  buildPolygonOptions(s);
  buildTools(s);
  wireOptions(s);
  listenPointer(s);
  // the keyboard pen: with the canvas focused the ring shows and the HUD says "Pen down" or "Pen up"
  s.canvasElement?.addEventListener("focus", () => s.brush.setFocus(true));
  s.canvasElement?.addEventListener("blur", () => s.brush.setFocus(false));
  refresh(s);
  return { ...shapesApi(s), ...editApi(s), ...toolsApi(s), ...masksApi(s), ...pointsApi(s), ...drawApi(s) };
}
