/**
 * The answers to the suggested boxes of the box Label screen: accept, reject, correct, Accept all, the region of click-to-segment and the forgotten rejections.
 * @module components/boxes/box-answers
 */

import { api } from "../../shell/api.js";
import { t } from "../../shell/i18n.js";
import { showToast } from "../../shell/toast.js";
import { typePath } from "../../shell/types.js";
import { UNDO_TOAST_MS } from "../label/label-config.js";
import { reviewSaved } from "./box-marks.js";
import { setTool } from "./box-nav.js";
import { announce, currentState } from "./box-paint.js";
import { UNDO_GROUP } from "./box-state.js";
import { rejectedRows } from "./box-strip.js";

/**
 * Select a row of the Shapes tab: a box of the person, or a suggestion (the box is then deselected so the strip
 * shows the answers of the suggestion).
 * @param {Object} s - the state of the screen (`createState`).
 * @param {string} id - the id of the box or of the suggestion.
 * @param {boolean} guess - true for a suggestion.
 * @param {"toggle"|"range"|null} [extend] - add the box to the selection (`toggle` also takes it out), or every box
 *   from the selected one to it (`range`); a suggestion is always selected alone.
 */
export function selectShape(s, id, guess, extend = null) {
  if (!guess && extend !== null && s.editor.toggle) {
    s.editor[extend === "range" ? "extendTo" : "toggle"](id);
    return;
  }
  if (!guess) {
    s.editor.select(id);
    return;
  }
  if (s.editor.selectedIds().length > 0) {
    s.editor.select(null);
  }
  s.review.select(id, true);
}

/**
 * Delete the selected boxes, or reject the selected suggestion when no box is selected (Delete, "Delete box").
 * @param {Object} s - the state of the screen (`createState`).
 */
export function deleteSelection(s) {
  if (s.editor.selectedIds().length > 0) {
    s.editor.deleteSelected();
  } else if (s.review.active()) {
    answerSuggestion(s, true);
  }
}

/**
 * Reject one suggestion (Delete or Reject on its row of the Shapes tab); after the last one of the image, say how
 * it starts to teach.
 * @param {Object} s - the state of the screen (`createState`).
 * @param {string} id - the suggestion.
 */
export function rejectSuggestion(s, id) {
  if (s.review.rejectOne(id) && s.review.count() === 0) {
    sayAllAnswered(s);
  }
}

/**
 * Answer the selected suggested box; after the last one of the image, say how it starts to teach.
 * @param {Object} s - the state of the screen (`createState`).
 * @param {boolean} reject - true for Reject, false for Accept.
 */
export function answerSuggestion(s, reject) {
  if ((reject ? s.review.reject() : s.review.accept()) && s.review.count() === 0) {
    sayAllAnswered(s);
  }
}

/**
 * Keep the image on screen once its last suggested box is answered: boxes may still be missing, and only an image
 * marked complete teaches the model (Mark complete then opens the next image when auto-advance is on).
 * @param {Object} s - the state of the screen (`createState`).
 */
export function sayAllAnswered(s) {
  if (currentState(s)?.complete) {
    return;
  }
  showToast(t(s.shaped ? "ui.maskreview.all_answered" : "ui.boxreview.all_answered"), { kind: "info", plain: true, group: "complete-pending" });
}

/**
 * Accept every Likely suggested box of the image that is shown (one write, one Undo); when none is left, say how
 * the image starts to teach.
 * @param {Object} s - the state of the screen (`createState`).
 */
export function acceptAll(s) {
  if (s.review.acceptAll() > 0 && s.review.count() === 0 && s.review.tally().total === 0) {
    sayAllAnswered(s);
  }
}

/**
 * Use the suggested region of the image from click-to-segment: accept it as a label and move to the brush.
 * @param {Object} s - the state of the screen (`createState`).
 */
export function useRegionSuggestion(s) {
  if (s.review.acceptRegion()) {
    setTool(s, "brush");
    announce(s, t("ui.sam.region.done"));
  }
}

/**
 * Forget the rejected boxes of a class on the image on screen (Info > Rejected > Forget), with Undo: the next
 * version may suggest them again.
 * @param {Object} s - the state of the screen (`createState`).
 * @param {string} classId - the class.
 * @param {boolean} restore - true to give them back (the Undo of the toast).
 * @returns {Promise<void>} resolves when the API has answered.
 */
export async function forgetRejected(s, classId, restore = false) {
  const image = s.queue.current();
  if (!image) {
    return;
  }
  const index = rejectedRows(s, currentState(s)).findIndex((row) => row.item.id === classId);
  await s.session.flush();
  try {
    const body = { rev: s.session.state(image.id)?.rev ?? 0, class_id: classId, ...(restore ? { restore: true } : {}) };
    const out = await api(`${typePath(s.project.id, s.project.type)}/suggestions/${image.id}/forget`, { method: "POST", body, quiet: true });
    reviewSaved(s, image.id, s.session.adopt(image.id, out));
  } catch (error) {
    if (!s.signal.aborted) {
      showToast(t("ui.review.not_saved"), { kind: "error", plain: true, actionLabel: t("ui.retry"), onAction: () => forgetRejected(s, classId, restore) });
    }
    return;
  }
  if (restore || s.signal.aborted || s.queue.current()?.id !== image.id) {
    return;
  }
  s.info.focusRejected(index);
  showToast(t("ui.label.rejected.forgotten"), { kind: "ok", plain: true, actionLabel: t("ui.label.undo"), timeout: UNDO_TOAST_MS, onAction: () => forgetRejected(s, classId, true), group: UNDO_GROUP });
}
