/**
 * The brush (`R`) and the eraser (`E`) of the segmentation types (docs/UX.md 4.1). The polygon editor (`polygon-editor.js`, in this folder) makes it and hands it the shapes, the selection
 * and the mask layer; every finished stroke goes back through the editor's `commit`, so undo, the Shapes list and the
 * saves work as for polygons (one undo step per stroke).
 *
 * The size is in pixels of the image (1 to 300, one log slider with its value, `[` and `]` by 15 %, Shift
 * 50 %). A ring shows it at the zoom now, in the outline sandwich (white, class colour, black, a centre dot);
 * the eraser's ring is white and black with a minus. A click stamps one disc, a drag paints, Shift+click draws a straight
 * stroke from the last stamp, the right button erases with the brush, Alt+click fills inside a closed outline. With
 * the canvas focused the arrows move the ring and Enter lowers or lifts the pen (arrows then paint). On a finger the
 * ring sits 56 px above it (below it near the top of the canvas); a second finger drops the stroke; while a pen is
 * near, fingers do not paint.
 *
 * A stroke paints the selected mask, or a new one with the current class; Esc or Done ends the object. The eraser
 * takes pixels from the selected mask, or from every mask it crosses.
 * @module components/shapes/mask-brush
 */

import { brushApi } from "./brush-api.js";
import { buildBrushDom, wireBrushOptions } from "./brush-dom.js";
import { listenBrush } from "./brush-pointer.js";
import { refresh } from "./brush-ring.js";
import { createState } from "./brush-state.js";

/**
 * Create the brush.
 * @param {Object} host - what the editor gives it.
 * @param {HTMLElement} host.surface - the surface of the shapes.
 * @param {Object} host.layer - the mask layer (`mask-layer.js`).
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
 * @param {Function} host.offerConvert - says that the eraser works on masks and offers to convert the selected polygon.
 * @param {Function} host.hasGuesses - tells whether suggestions wait for an answer on the image.
 * @param {Function} host.coarse - tells whether a finger is the pointer.
 * @returns {Object} the brush: `options`, `setTool`, `tool`, `active`, `painting`, `hidden`, `hud`, `resize`,
 *   `penToggle`, `penMove`, `penDown`, `escape`, `cancel`, `fillHoles`, `setZoom`, `refresh` and `size`.
 */
export function createMaskBrush(host) {
  const s = createState(host);
  buildBrushDom(s);
  wireBrushOptions(s);
  listenBrush(s);
  refresh(s);
  return brushApi(s);
}
