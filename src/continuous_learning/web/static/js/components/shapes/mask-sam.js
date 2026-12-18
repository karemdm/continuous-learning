/**
 * Click-to-segment (`S`) of the segmentation types . The
 * polygon editor (`polygon-editor.js`) makes it like the brush and hands it the shapes and the mask layer.
 *
 * A click adds a positive point, a right click or `Alt+click` a negative one (on a finger, the +/- toggle of the
 * option strip), a drag over 4 px draws a box; points and a box combine to refine. Each change asks the server for
 * masks (`POST .../ml/sam/decode`, SAM 2.1 in a warm worker): one or two prompts give three candidates, smallest
 * first ("Part", "Piece", "Whole"), shown in a popover; `,` and `.` walk them; "Best guess" marks the one the
 * network rates highest, only when it rated them all. The current candidate is a preview on the canvas, never a
 * label: Enter (or Accept) keeps it as polygons of the person, one per separate part (specks left out), as an
 * accepted suggestion; Esc drops the prompts, Backspace removes the last one. A label of the person is never
 * changed: each accepted polygon is a new object.
 *
 * The encoder runs once per image (`POST .../ml/sam/prepare`, a job on the device lane): while it runs a pill says
 * so, with Cancel; clicks wait as hollow markers and are decoded when it is done. The next image is prepared ahead.
 * @module components/shapes/mask-sam
 */

import { samActApi, samStateApi } from "./sam-api.js";
import { buildSamDom, loadEngines, wireSamOptions } from "./sam-dom.js";
import { listenSam } from "./sam-pointer.js";
import { createState } from "./sam-state.js";

/**
 * Create the click-to-segment tool.
 * @param {Object} host - what the editor gives it.
 * @param {HTMLElement} host.surface - the surface of the shapes.
 * @param {HTMLElement|null} host.frame - the canvas element (the pill and the popover stay put while it zooms).
 * @param {Object} host.layer - the mask layer (`mask-layer.js`).
 * @param {Object|null} host.service - the calls to the server: `prepare(ids, consent)`, `decode(body)`,
 *   `job(id)`, `cancel(id)`, `outline(body)` (the polygons of a candidate), `consent(error)` (asks the person, resolves true to download) and `close()`; null
 *   when the screen has none (the tool then stays out of the rail).
 * @param {Function} host.shapes - gives the shapes now.
 * @param {Function} host.visible - gives the shapes that are not hidden.
 * @param {Function} host.currentClass - gives the class a new mask takes, or null.
 * @param {Function} host.classOf - gives the class of an id.
 * @param {Function} host.pixels - gives the bits of a mask (undefined while they are read, null when none).
 * @param {Function} host.toImage - turns a pointer into a relative point.
 * @param {Function} host.newId - gives a new id.
 * @param {Function} host.imageSize - gives the image in pixels, `{width, height}`.
 * @param {Function} host.hasRegion - tells whether the image has a suggested region to use.
 * @param {Function} host.useRegion - accepts the suggested region and moves to the brush.
 * @param {Function} host.nextReady - takes true when the encoding of the next image is cached, false when it is not.
 * @param {Function} host.commit - takes the new list of shapes, the kind of change and the id to select.
 * @param {Function} host.paintHud - writes the HUD again.
 * @param {Function} host.say - shows and says a short sentence (`key`, `params`).
 * @param {Function} host.coarse - tells whether a finger is the pointer.
 * @param {Function} host.picture - gives the image element on screen, or null (for the thumbnails).
 * @returns {Object} the tool: `options`, `setTool`, `active`, `busy`, `hud`, `setImage`, `accept`, `discard`,
 *   `removeLast`, `walk`, `escape`, `cancel`, `refresh` and `close`.
 */
export function createMaskSam(host) {
  const s = createState(host);
  buildSamDom(s);
  wireSamOptions(s);
  listenSam(s);
  loadEngines(s);
  return { ...samStateApi(s), ...samActApi(s) };
}
