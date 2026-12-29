/**
 * The Label screen of an annotation type whose label is a set of boxes (detection), in the same workspace as
 * classification (docs/UX.md 4.1): header strip, collapsible queue, tool rail, the image with
 * its boxes, the bottom bar and the right panel with the Classes, Shapes and Info tabs.
 *
 * The rail lists only the tools of the type: Select and move (V), Box (B) and Pan (hold Space), then the queue and
 * the image adjustments. A new box takes the current class (the one highlighted in the Classes tab; keys 1 to 9 or
 * the search set it, and also change the class of the selected box). Everything works with the keyboard alone:
 * Enter accepts the selected suggested box (as its button says), and with nothing to answer and the Box tool it adds
 * a box in the middle of the view (`box-keys.js`); the arrows move the selected box (Shift: 10 px),
 * Ctrl and the arrows resize it, Tab walks the boxes, Delete removes (a suggested box: rejects it), Ctrl+Z and
 * Ctrl+Shift+Z undo and redo, Esc cancels. Overlapping boxes can always be reached: the smallest one under the
 * pointer takes a click, a repeated click goes to the next one, and the Shapes tab lists every box and suggestion
 * with its eye. O cycles the fill (0, 20, 35, 70, 100 %), holding H hides the boxes and T goes to the next type.
 *
 * Negatives are explicit (family contract 2.4): "Mark complete" (Ctrl+Enter) says every object of the image is
 * drawn, so the rest is background; N marks the current class "not here"; an image with no boxes offers "Nothing
 * to find here" (complete with no boxes, one click, undoable). An image whose suggested boxes wait for an answer is
 * not marked complete: a message asks to answer them first. Without them a missing box is unknown. The image
 * state is shown with an icon and a word: Unknown, Has boxes, Complete.
 * Changes are drawn at once and saved in the background (`box-session.js`).
 *
 * The geometry checks show under the editor as a quiet strip (`geometry-strip.js`): the object is
 * outlined, Fix selects it, "Ignore this" remembers it and the strip can be closed; it never blocks saving and never
 * changes a label. The "Issues" button of the queue (`geometry-filter.js`) lists only the images with issues.
 *
 * The screen is one state object (`box-state.js`) that module-level functions read and write: `box-open.js` reads the
 * scope, `box-build.js` builds the widgets, and `box-paint.js`, `box-strip.js`, `box-marks.js`, `box-answers.js`,
 * `box-data.js`, `box-nav.js` and `box-shortcuts.js` hold what the screen does.
 * @module components/boxes/box-screen
 */

import { setScreenVariant } from "../../shell/help-dialog.js";
import { t } from "../../shell/i18n.js";
import { buildIssuesFilter, countLater } from "../geometry-filter.js";
import { buildGeometryStrip } from "../geometry-strip.js";
import { buildCheck } from "../label/label-check.js";
import { chooseReview, refreshSummary } from "./box-data.js";
import { setTool, showEmptyState, showImage } from "./box-nav.js";
import { initReview, openScope } from "./box-open.js";
import { createState, isStarted } from "./box-state.js";
import { buildBar, buildEditor, buildHeader, buildPanels, buildRail, buildReview, buildScope, buildStage, finishMount, paintLanguage, wireButtons } from "./box-build.js";
import { registerHeld, registerKeys } from "./box-shortcuts.js";

/**
 * Tell whether an image of the queue has a label to check: what the editor holds once it was read, else what the
 * list says (its boxes and the complete mark).
 * @param {Object} s - the state of the screen (`session`).
 * @param {{id: string, boxes?: number, complete?: boolean}} image - the image of the queue.
 * @returns {boolean} true when it has a shape or a mark.
 */
function labeledNow(s, image) {
  const state = s.session.state(image.id);
  return state ? isStarted(state) : (image.boxes ?? 0) > 0 || Boolean(image.complete);
}

/**
 * What "Check labels" does on this screen (`components/label/label-check.js`): the label of an image is its set of shapes
 * (with the complete and "not here" marks); the person fixes them in the editor and C checks what is there, saved
 * first. A check is said with the name of the image.
 * @type {import("../label/label-check.js").CheckScreen}
 */
const CHECK_SCREEN = {
  showImage,
  showEmpty: (s, text, action) => showEmptyState(s, { title: t("ui.check.title"), text, action, link: null }),
  chooseReview,
  refreshSummary,
  labeled: labeledNow,
  settle: (s, image) => s.session.settle(image.id),
  name: (s, image) => image.name,
  help: (s) => s.say("ui.boxes.check.help"),
  hint: (s) => s.say("ui.boxes.check.hint"),
};

/**
 * Fix of the strip of the geometry checks: take the Select tool, select the object and zoom on it, so it can be
 * moved, resized or deleted at once however small it is (the editor shows its handles; the Shapes tab its row; 0
 * fits the image again).
 * @param {Object} s - the state of the screen.
 * @param {string} id - the object id.
 */
function fixObject(s, id) {
  setTool(s, "select");
  s.editor.select(id);
  const object = s.editor.boxes().find((box) => box.id === id);
  if (object) {
    s.canvas.frame(object.bbox);
  }
  s.canvas.element.focus({ preventScroll: true });
}

/**
 * Mount the Label screen of a box type.
 * @param {HTMLElement} root - the page (the cloned `view-label` template).
 * @param {Object} project - the project with `type`, `typeList` and `classes` of that type (see `withTypes`).
 * @param {AbortSignal} signal - aborted when the person leaves the page.
 * @param {{task: number, job: number|null}|null} scope - label only the images of this task or job.
 * @param {Function} restart - draws the page again (after the type changed).
 * @returns {Promise<void>} resolves when the first image is shown (or the empty state).
 */
export async function mountBoxes(root, project, signal, scope, restart) {
  const s = createState({ root, project, signal, scope, restart });
  if (!(await openScope(s))) {
    return;
  }
  initReview(s);
  setScreenVariant(project.id, "label", s.shaped ? "label_shapes" : "label_boxes");  // what the Help says about this screen
  buildHeader(s);
  buildStage(s);
  buildEditor(s);
  buildReview(s);
  buildRail(s);
  buildPanels(s);
  buildBar(s);
  wireButtons(s);
  registerKeys(s);
  registerHeld(s);
  buildScope(s);
  buildCheck(s, CHECK_SCREEN);
  buildGeometryStrip(s);
  buildIssuesFilter(s);
  s.onGeometryFix = (id) => fixObject(s, id);
  s.onGeometryChange = () => countLater(s);
  document.addEventListener("cl:language", () => paintLanguage(s), { signal });
  await finishMount(s);
}
