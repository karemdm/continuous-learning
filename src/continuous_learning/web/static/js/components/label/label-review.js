/**
 * The review of suggestions on the Label screen: the summary, the filters, the versions and the answers that take images out of the list.
 * @module components/label/label-review
 */

import { api } from "../../shell/api.js";
import { t } from "../../shell/i18n.js";
import { ALL, withClassIds } from "../../shell/image-filter.js";
import { writeSetting } from "../../shell/store.js";
import { showToast } from "../../shell/toast.js";
import { readProjectSummary, readScopeSummary } from "../label-scope.js";
import { scopeQuery } from "../scope-bar.js";
import { SUMMARY_DELAY_MS } from "./label-config.js";
import { loadSuggestion } from "./label-nav.js";
import { paintCurrent, paintLegend, showEnd } from "./label-paint.js";

/**
 * Read the numbers the screen works on: those of the job (or task) it is scoped to, else of the whole project.
 * @param {Object} s - the state of the editor.
 * @returns {Promise<Object>} `{total_images, labeled, unlabeled, per_class}`.
 */
export function readSummary(s) {
  return s.scope ? readScopeSummary(s.project.id, s.project.type, s.scope) : readProjectSummary(s.base);
}

/**
 * Read the three buckets of the scope and the suggestions per level (`suggestions` of the summary).
 * @param {Object} s - the state of the editor.
 * @returns {Promise<Object|null>} the counts, or null when they could not be read.
 */
export async function readReview(s) {
  const query = new URLSearchParams(s.scope ? scopeQuery(s.scope) : {});
  for (const id of s.classIds) {
    query.append("class_id", id);
  }
  try {
    return (await api(`${s.base}/labels/summary?${query}`, { quiet: true })).suggestions ?? null;
  } catch (error) {
    return null;
  }
}

/**
 * Build the filter of a segment of the review.
 * @param {Object} s - the state of the editor.
 * @param {"to_label"|"review"|"labeled"} segment - the segment.
 * @param {string|null} [level] - the level of "Suggestions to review", or null for all.
 * @returns {Object} the filter of the queue.
 */
export function segmentFilter(s, segment, level = null) {
  return { kind: segment, classIds: s.classIds, level, includeReference: s.includeHeld, order: s.order };
}

/**
 * Show the images of a segment of the review (the person changed the segment, the level or the toggle).
 * @param {Object} s - the state of the editor.
 * @param {{segment: string|null, level: string|null, includeReference: boolean, order: string}} state - the review
 *   filter.
 */
export function applyReview(s, state) {
  const held = state.includeReference !== s.includeHeld;
  s.includeHeld = state.includeReference;
  if (state.order !== s.order) {
    s.order = state.order;
    writeSetting(s.orderKey, s.order);
  }
  s.filter = state.segment === null ? withClassIds(ALL, s.classIds) : segmentFilter(s, state.segment, state.level);
  s.filters.set(s.filter);
  s.queue.reload(s.filter);
  if (held) {
    refreshSummary(s);
  }
}

/**
 * Change the review filter from the screen itself (an empty state, Shift+R) as if the person had.
 * @param {Object} s - the state of the editor.
 * @param {Object} next - what changes.
 */
export function chooseReview(s, next) {
  s.reviewFilter.set(next);
  applyReview(s, s.reviewFilter.state());
}

/**
 * Forget the rejections of a class on the image on screen (Info > Rejected > Forget), with Undo.
 * @param {Object} s - the state of the editor.
 * @param {string} classId - the class.
 * @returns {Promise<void>} resolves when the API has answered.
 */
export async function forget(s, classId) {
  const image = s.queue.current();
  if (!image) {
    return;
  }
  const rows = (s.session.cached(image.id)?.rejected ?? []).filter((row) => !row.forgotten_at);
  const index = rows.findIndex((row) => row.class_id === classId);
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
    timeout: 6000,
    onAction: () => forgetOnAction(s, classId, image),
  });
}

/**
 * The `onAction` callback of `forget`.
 * @param {Object} s - the state of the screen.
 */
async function forgetOnAction(s, classId, image) {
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
 * Read the summary from the API and redraw the progress and the counts.
 * @param {Object} s - the state of the editor.
 */
export async function refreshSummary(s) {
  try {
    s.summary = await readSummary(s);
    s.progress.update(s.summary);
    s.picker.setCounts(s.summary.per_class);
    if (s.endNote) {
      showEnd(s);
    }
    s.review = (await readReview(s)) ?? s.review;
    s.reviewFilter.setCounts(s.review, s.loadedModel);
    paintLegend(s);
    checkVersion(s);
    paintCurrent(s);
    s.learn.refresh();
  } catch (error) {
    /* the numbers on screen stay; the next write or focus asks again */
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
 * Show, and the list, the open image and the focus stay as they are until the person presses it.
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
