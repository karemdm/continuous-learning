/**
 * The Label screen of one project, a workspace that fits the window: the header strip (title, project and the
 * progress in one line), then the collapsible queue, the stage (tool rail, the image with all the free space,
 * previous / next / zoom / undo) and the right panel with its tabs (Classes, Info). The page does not scroll
 * on a computer; each panel scrolls inside itself. On a phone the image gets about half of the height with the
 * classes under it.
 *
 * One class per image. The person clicks a class, presses its number (1 to 9), types part of its name, or picks
 * one of the recent classes; the label is saved at once and the next image opens (unless auto-advance is off).
 * Above the work area the review filter splits the images in scope into To label, Suggestions to review and
 * Labeled; in "Suggestions to review" (Uncertain first) Accept (Enter, A), another class (a digit or the picker)
 * and Reject (X) take the image out of the list at once and open the next one, with Undo on a toast (U, Ctrl+Z).
 * Images kept to measure are left out unless the person includes them; their suggestion is then drawn only after
 * "Show suggestion", so a blind label stays possible.
 * Everything the person does is drawn immediately and confirmed by the API in the background; an old `rev`
 * (another tab labelled the image first) opens a dialog that says what is there and offers "keep" or "use mine".
 * The markup comes from `<template id="view-label">`; this module fills and drives it.
 * @module components/label/label-screen
 */

import { t } from "../../shell/i18n.js";
import { askedImage } from "../review/review-scope.js";
import { isAcceptKey, isLetter, readScope } from "./label-helpers.js";
import {
  buildFilters,
  buildPanels,
  buildQueue,
  buildScopeBar,
  buildStage,
  initReview,
  initScope,
  initView,
  loadSummary,
  loadTasks,
  restoreScope,
} from "./label-init.js";
import { buildCheck } from "./label-check.js";
import { showImage } from "./label-nav.js";
import { showEmptyState } from "./label-paint.js";
import { chooseReview, refreshSummary } from "./label-review.js";
import { createState } from "./label-state.js";
import { registerKeys, showScreen, wireButtons, wireEvents } from "./label-wire.js";

/**
 * What "Check labels" does on this screen (`components/label/label-check.js`): the label of an image is its class, and a
 * check is said with the name of the class.
 * @type {import("./label-check.js").CheckScreen}
 */
const CHECK_SCREEN = {
  showImage,
  showEmpty: showEmptyState,
  chooseReview,
  refreshSummary,
  labeled: (s, image) => Boolean(image.label),
  name: (s, image) => s.byId.get(image.label.class_id)?.name ?? image.label.class_id,
  keep: (s, check) => s.session.keepCheck(check),
  take: (s, check) => s.session.takeCheck(check),
  help: () => t("ui.check.open_help"),
  hint: () => t("ui.check.hint"),
};

/**
 * Mount the Label screen.
 * @param {HTMLElement} root - the page (the cloned `view-label` template).
 * @param {{id: string, name: string, type: string, classes: Array<{id: string, name: string, color: string}>}} project - the
 *   project, with the annotation type worked on and its classes (see `withTypes`).
 * @param {AbortSignal} signal - aborted when the person leaves the page.
 * @param {{task: number, job: number|null}|null} [scope] - label only the images of this task or job (null: the whole project).
 * @returns {Promise<void>} resolves when the first image is shown (or the empty state).
 */
export async function mountLabel(root, project, signal, scope = null) {
  const s = createState(root, project, signal, scope);
  initScope(s);
  await loadTasks(s);
  if (await restoreScope(s) || signal.aborted) {
    return;
  }
  initReview(s);
  if (!(await loadSummary(s))) {
    return;
  }
  initView(s);
  buildFilters(s);
  buildStage(s);
  buildQueue(s);
  buildPanels(s);
  buildScopeBar(s);
  buildCheck(s, CHECK_SCREEN);
  wireButtons(s);
  registerKeys(s);
  wireEvents(s);
  showScreen(s);
  await s.queue.reload(s.filter, askedImage(s.asked));  // Open in Label of the image viewer of Data: that image
}

export { isAcceptKey, isLetter, readScope } from "./label-helpers.js";
