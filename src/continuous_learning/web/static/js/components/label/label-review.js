/**
 * The review of suggestions on the Label screen: the summary, the filters, the versions, the Likely level chosen in
 * Evaluate for the version on screen and the answers that take images out of the list.
 * @module components/label/label-review
 */

import { api, errorText } from "../../shell/api.js";
import { t } from "../../shell/i18n.js";
import { showToast } from "../../shell/toast.js";
import { batchDoneText, openBoxBatch, undoneText } from "../boxes/box-batch.js";
import { readCheckCounts } from "./label-check.js";
import { readOpening, syncJobFinish } from "./label-scope.js";
import { readLabelSummary, showSegment } from "../review/review-scope.js";
import { scopeQuery } from "../scope-bar.js";
import { SUMMARY_DELAY_MS, UNDO_TOAST_MS } from "./label-config.js";
import { loadSuggestion } from "./label-nav.js";
import { paintCurrent, paintLegend, paintQueueCount, showEnd } from "./label-paint.js";

/**
 * Read the three buckets of the scope and the suggestions per level (`suggestions` of the summary).
 * @param {Object} s - the state of the editor.
 * @returns {Promise<Object|null>} the counts, or null when they could not be read.
 */
export async function readReview(s) {
  return (await readLabelSummary(s.base, s.scope, s.classIds))?.suggestions ?? null;
}

/**
 * Show the images of a segment of the review (the person changed the segment, the level or the toggle).
 * @param {Object} s - the state of the editor.
 * @param {{segment: string|null, level: string|null, includeReference: boolean, order: string}} state - the review
 *   filter.
 * @param {{id: string, index: number}|null} [keep] - the image to open in the new list, else its first.
 */
export function applyReview(s, state, keep = null) {
  if (showSegment(s, state, keep)) {
    refreshSummary(s);
  }
}

/**
 * Change the review filter from the screen itself (an empty state, Shift+R) as if the person had.
 * @param {Object} s - the state of the editor.
 * @param {Object} next - what changes.
 * @param {{id: string, index: number}|null} [keep] - the image to open in the new list, else its first.
 */
export function chooseReview(s, next, keep = null) {
  s.reviewFilter.set(next);
  applyReview(s, s.reviewFilter.state(), keep);
}

/**
 * Open "Suggestions to review" when the list of images to label is empty while suggestions wait for an answer (a
 * newer version just made them), so the person lands on them and not on an empty list.
 * @param {Object} s - the state of the editor.
 * @returns {boolean} true when the filter changed.
 */
export function showWaitingSuggestions(s) {
  const toLabel = s.filter.kind === "to_label" || s.filter.kind === "unlabeled";
  if (!toLabel || s.queue.state().total > 0 || (s.review?.to_review ?? 0) === 0) {
    return false;
  }
  chooseReview(s, { segment: "review", level: null });
  return true;
}

/**
 * Forget the rejections of a class on the image on screen (Info > Rejected > Forget), with Undo.
 * @param {Object} s - the state of the editor.
 * @param {string|null} classId - the class; null for a rejected "None of these".
 * @returns {Promise<void>} resolves when the API has answered.
 */
export async function forget(s, classId) {
  const image = s.queue.current();
  if (!image) {
    return;
  }
  const rows = (s.session.cached(image.id)?.rejected ?? []).filter((row) => !row.forgotten_at);
  const index = rows.findIndex((row) => (classId === null ? row.kind === "none" : row.kind !== "none" && row.class_id === classId));
  const outcome = await s.session.forget(image.id, classId);
  if (s.signal.aborted || s.queue.current()?.id !== image.id) {
    return;
  }
  paintCurrent(s);
  if (outcome.status !== "ok") {
    showToast(t("ui.review.not_saved"), { kind: "error", plain: true, actionLabel: t("ui.retry"), onAction: () => forget(s, classId) });
    return;
  }
  s.info.focusRejected(index);
  showToast(t("ui.label.rejected.forgotten"), {
    kind: "ok",
    plain: true,
    actionLabel: t("ui.label.undo"),
    timeout: UNDO_TOAST_MS,
    onAction: () => undoForget(s, classId, image),
  });
}

/**
 * Undo of the toast of `forget`: the rejections are back, and the image on screen shows them again.
 * @param {Object} s - the state of the screen.
 * @param {string|null} classId - the class whose rejections were forgotten (null: "None of these").
 * @param {Object} image - the image.
 */
async function undoForget(s, classId, image) {
  await s.session.forget(image.id, classId, true);
  if (s.queue.current()?.id === image.id) {
    paintCurrent(s);
  }
}

/**
 * Fetch the true numbers a moment after the last write (also catches changes made in another tab).
 * @param {Object} s - the state of the editor.
 */
export function scheduleSummary(s) {
  window.clearTimeout(s.summaryTimer);
  s.summaryTimer = window.setTimeout(() => refreshSummary(s), SUMMARY_DELAY_MS);
}

/**
 * Read the summary from the API (one request gives the numbers and the review) and redraw the progress and the
 * counts.
 * @param {Object} s - the state of the editor.
 */
export async function refreshSummary(s) {
  window.clearTimeout(s.summaryTimer);  // a read already planned (the end of a write) would only repeat this one
  try {
    s.goal?.refresh();  // asks for the same summary now, so both share one request
    const opening = await readOpening(s.base, s.project, s.scope, s.classIds, false);
    s.summary = opening.summary;
    s.progress.update(s.summary);
    syncJobFinish(s);  // "Mark job completed" once every image of the job is labeled
    s.picker.setCounts(s.summary.per_class);
    s.review = opening.review.suggestions ?? s.review;
    s.reviewFilter.setCounts(s.review, s.loadedModel);
    if (s.endNote) {
      showEnd(s);  // after the review counts: a learning turns the images to label into suggestions to review
    }
    paintQueueCount(s);
    paintLegend(s);
    checkVersion(s);
    showChosenLevel(s);
    paintCurrent(s);
    s.learn.refresh();
    if (s.check) {
      readCheckCounts(s);  // a changed label is not checked any more: "Check labels (n)" follows
    }
  } catch (error) {
    /* the numbers on screen stay; the next write or focus asks again */
  }
}

/**
 * Show the Likely level chosen in Evaluate for the version whose suggestions are on screen and, when it was made with
 * a target, the level it used or that it kept its own (read once per version).
 * @param {Object} s - the state of the editor.
 */
export async function showChosenLevel(s) {
  const model = s.loadedModel ?? null;
  if (!s.likelyNote || model === s.likelyModel) {
    return;
  }
  s.likelyModel = model;
  if (model === null) {
    s.likelyNote.show(null);
    return;
  }
  try {
    const card = await api(`${s.base}/models/${model}`, { quiet: true });
    if (s.likelyModel === model) {
      s.likelyNote.show(model, card.likely_choice ?? null, card.likely_level ?? null);
    }
  } catch (error) {
    s.likelyNote.show(null);  // the line is only a reminder: without the card it stays hidden
  }
}

/**
 * Read again what the open image gets from the first version: its suggestion (chip, level, outline) and its score
 * map were asked for before any version existed, so they would stay empty until another image was opened.
 * @param {Object} s - the state of the editor.
 */
function readOpenAgain(s) {
  const image = s.queue.current();
  if (!image || image.label) {
    return;
  }
  s.suggestions.forget(image.id);
  loadSuggestion(s, image);
  s.where?.setImage(image.id);
}

/**
 * Compare the version the suggestions come from now with the one on screen. The first version just fills the list
 * (nothing was under the hands of the person); a newer one changes the line of the model to "Updated by mN" with
 * Show, and the list, the open image and the focus stay as they are until the person presses it. With no image left
 * to label or to review the newer version is taken at once: there is nothing for it to show.
 * @param {Object} s - the state of the editor.
 */
export function checkVersion(s) {
  const latest = s.review?.model ?? null;
  if (latest === null) {
    return;
  }
  if (s.loadedModel === null) {
    s.loadedModel = latest;
    s.hasModel = true;
    s.reviewFilter.setModel(true);
    s.reviewFilter.setCounts(s.review, s.loadedModel);
    paintLegend(s);
    if (s.filter.kind === "review" && s.queue.state().total === 0) {
      s.queue.reload(s.filter);  // the "Learn first" empty state is replaced in place by the list
    } else {
      readOpenAgain(s);
    }
    return;
  }
  if (latest !== s.loadedModel && !s.review.to_review && !s.review.to_label) {
    s.loadedModel = latest;  // no image is left to suggest for: the newer version changes nothing on screen
    s.reviewFilter.setCounts(s.review, latest);
  }
  s.reviewFilter.setNewer(latest === s.loadedModel ? null : latest);
}

/**
 * Move the counts of the review at once (the summary corrects them after the write).
 * @param {Object} s - the state of the editor.
 * @param {string|null} level - the level of the suggestion answered.
 * @param {"to_label"|"labeled"} to - the bucket the image goes to.
 * @param {number} step - -1 when it leaves the review, 1 when an undo brings it back.
 */
export function shiftReview(s, level, to, step) {
  if (!s.review) {
    return;
  }
  s.review = { ...s.review, to_review: Math.max(0, s.review.to_review + step), [to]: Math.max(0, s.review[to] - step) };
  if (level && level in s.review) {
    s.review[level] = Math.max(0, s.review[level] + step);
  }
  s.reviewFilter.setCounts(s.review, s.loadedModel);
  paintLegend(s);
}

/**
 * Open the dialog that accepts the Likely suggestions of the scope as they are, after a sample was checked (the
 * counts are of the whole scope, whatever classes the list shows).
 * @param {Object} s - the state of the editor.
 * @returns {Promise<void>} resolves when the dialog is open (a toast says why when the counts could not be read).
 */
export async function openBatch(s) {
  if (s.batchOpen || (s.review?.likely ?? 0) === 0) {
    return;
  }
  s.batchOpen = true;
  try {
    const query = new URLSearchParams(s.scope ? scopeQuery(s.scope) : {});
    const out = await api(`${s.base}/suggestions/summary?${query}`, { quiet: true });
    const dialog = openBoxBatch({
      base: s.base,
      scope: s.scope,
      whole: true,
      likely: { boxes: out.boxes.likely ?? 0, images: out.images.likely ?? 0 },
      className: (id) => s.byId.get(id)?.name ?? id,
      onDone: (result, undone) => batchDone(s, result, undone),
      closeWhenDone: true,
    });
    dialog.element.addEventListener("close", () => { s.batchOpen = false; }, { once: true });
  } catch (error) {
    s.batchOpen = false;
    showToast(errorText(error), { kind: "error" });
  }
}

/**
 * Read again the list and the counts after a batch changed the labels of some images under the screen.
 * @param {Object} s - the state of the screen.
 * @param {Array<{image_id: string}>} written - the images the batch wrote.
 */
function readAfterBatch(s, written) {
  const ids = written.map((item) => item.image_id);
  s.session.drop(ids);
  for (const id of ids) {
    s.suggestions.forget(id);
  }
  const image = s.queue.current();
  s.queue.reload(s.filter, image ? { id: image.id, index: s.queue.index() } : null);
  refreshSummary(s);
}

/**
 * An "Accept as they are" ended: say how many images it accepted, with an Undo (also Ctrl + Z).
 * @param {Object} s - the state of the screen.
 * @param {Object} result - the result of the job (`accepted`, `images`, `written`).
 * @param {boolean} undone - true when the dialog already took it back.
 */
function batchDone(s, result, undone) {
  readAfterBatch(s, result.written);
  if (undone) {
    return;
  }
  s.session.keepBatch(result.written);
  paintCurrent(s);
  showToast(batchDoneText("ui.boxbatch.class.", result), { kind: "ok", plain: true, timeout: 10000, group: "label-batch", actionLabel: t("ui.label.undo"), onAction: () => undoBatchAnswer(s, result.written) });
}

/**
 * The Undo of the message of a batch: take it back, unless Ctrl + Z already did.
 * @param {Object} s - the state of the screen.
 * @param {Array<{image_id: string, rev: number}>} written - the images the batch wrote.
 * @returns {Promise<void>} resolves when the images are read again.
 */
async function undoBatchAnswer(s, written) {
  const outcome = await s.session.undoBatch(written);
  if (outcome !== null && !s.signal.aborted) {
    batchUndone(s, outcome);
  }
}

/**
 * Show how taking back a batch went and read the images again.
 * @param {Object} s - the state of the screen.
 * @param {Object} outcome - `{status, batch, undone, skipped}` or `{status: "error", batch, error}`.
 */
export function batchUndone(s, outcome) {
  readAfterBatch(s, outcome.batch);
  paintCurrent(s);
  if (outcome.status === "ok") {
    showToast(undoneText(outcome), { kind: outcome.skipped.length === 0 ? "ok" : "warn", group: "label-batch" });
  } else {
    showToast(t("ui.label.undo.failed", { reason: errorText(outcome.error) }), { kind: "error" });
  }
}
