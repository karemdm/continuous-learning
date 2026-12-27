/**
 * The Label screen of a project with several classes per image: a class (its row or its number key) is added to the
 * classes of the image or taken out of them, "None of these" labels the image with none of the classes, and
 * accepting a suggestion gives the image every class it suggests (an answer to the suggestion, see `label-answer.js`).
 * Each change sends the whole set with the `rev` seen (`PUT .../labels/{image}/classes`), is drawn at once and
 * corrected from what the API answers; Undo and Redo give the set back.
 * @module components/label/label-multi
 */

import { formatList } from "../../shell/format.js";
import { t } from "../../shell/i18n.js";
import { pushRecent } from "../../shell/recent-classes.js";
import { showToast } from "../../shell/toast.js";
import { CLASSIFICATION } from "../../shell/types.js";
import { adaptNone, labelClasses } from "../class-set.js";
import { undoOf } from "./label-answer.js";
import { ANSWER_TOASTS, UNDO_TOAST_MS } from "./label-config.js";
import { sameSet, setOfLabel } from "./label-session.js";
import { advance, goTo, openAt, showImage } from "./label-nav.js";
import { paintCurrent, showEnd } from "./label-paint.js";
import { refreshSummary, shiftReview } from "./label-review.js";
import { q } from "./label-state.js";

/**
 * Tell whether the screen labels a project with several classes per image.
 * @param {Object} project - the project as the page has it (`type`, `multi_label`).
 * @returns {boolean} true for the classification type of such a project.
 */
export function isMultiLabel(project) {
  return project.type === CLASSIFICATION && project.multi_label === true;
}

/**
 * Give the image the list reads its label of "none of these" (see `adaptNone`).
 * @param {Object} s - the state of the editor.
 * @returns {Function|null} the function for the queue, or null in a project with one class per image.
 */
export function queueAdapter(s) {
  return s.multi ? adaptNone : null;
}

/**
 * Give the classes of the image on screen as a set: null when it has no label, empty for "none of these".
 * @param {Object|null} image - the image of the queue.
 * @returns {string[]|null} the classes.
 */
export function setOf(image) {
  return image?.label ? [...labelClasses(image)] : null;
}

/**
 * Turn a set of classes into the label the queue keeps.
 * @param {string[]|null} classes - the classes (null: no label).
 * @param {string} source - how the classes were set.
 * @param {number} rev - the revision.
 * @returns {Object|null} the label.
 */
function labelOf(classes, source, rev) {
  return classes === null ? null : { class_id: classes[0] ?? null, classes, source, rev };
}

/**
 * Change the classes shown for an image everywhere (strip, counts, current strip, picker), before the API answers.
 * @param {Object} s - the state of the editor.
 * @param {Object} image - the image of the queue.
 * @param {string[]|null} next - the classes it gets (null: no label).
 * @param {string} [source] - how the person decided (`human`, or `confirmed` for an accepted suggestion).
 */
export function applySet(s, image, next, source = "human") {
  const before = setOf(image);
  if (sameSet(before, next)) {
    return;
  }
  const counts = { ...s.summary.per_class };
  for (const id of before ?? []) {
    counts[id] = Math.max(0, (counts[id] ?? 0) - 1);
  }
  for (const id of next ?? []) {
    counts[id] = (counts[id] ?? 0) + 1;
  }
  const labeled = s.summary.labeled + (next !== null ? 1 : 0) - (before !== null ? 1 : 0);
  s.summary = { ...s.summary, per_class: counts, labeled, unlabeled: s.summary.total_images - labeled };
  image.checked_at = null;
  s.queue.setLabel(image.id, labelOf(next, source, s.session.cached(image.id)?.rev ?? 0));
  s.progress.update(s.summary);
  s.picker.setCounts(counts);
  if (s.endNote) {
    showEnd(s);
  }
  if (s.queue.current()?.id === image.id) {
    s.picker.setCurrent(next ?? []);
    paintCurrent(s);
  }
}

/**
 * Take an image out of "Suggestions to review" when a person labels it there (it is answered), so the next one opens.
 * @param {Object} s - the state of the editor.
 * @param {Object} image - the image.
 * @returns {Object|null} what `queue.remove` gave, or null when the image stays in the list.
 */
function leaveReview(s, image) {
  if (s.filter.kind !== "review" || image.label) {
    return null;
  }
  const removed = s.queue.remove(image.id);
  s.answered.set(image.id, { image, index: removed?.index ?? null, suggestion: image.suggestion ?? null });
  shiftReview(s, image.suggestion?.level ?? null, "labeled", -1);
  s.suggestions.forget(image.id);
  s.openSuggestion = null;
  return removed;
}

/**
 * Say that an image left "Suggestions to review" with the classes a person picked, with Undo (U or Ctrl+Z).
 * @param {Object} s - the state of the editor.
 * @param {string} imageId - the image.
 * @param {string[]} classes - the classes given (none for "None of these").
 */
function sayLeft(s, imageId, classes) {
  const names = classes.map((id) => s.byId.get(id)?.name ?? id);
  const text = names.length > 0 ? t("ui.review.corrected", { name: formatList(names) }) : t("ui.review.labeled_none");
  showToast(text, { kind: "ok", plain: true, group: ANSWER_TOASTS, actionLabel: t("ui.label.undo"), onAction: () => undoOf(s, imageId), timeout: UNDO_TOAST_MS });
}

/**
 * Save the classes of an image, drawn at once, and correct the screen from what the API answers.
 * @param {Object} s - the state of the editor.
 * @param {Object} image - the image.
 * @param {string[]|null} next - the classes (empty: "none of these"; null clears the label).
 * @param {"click"|"key"|null} how - how the person picked them.
 * @param {boolean} [moveOn=false] - open the next image right away (auto-advance).
 * @returns {Promise<void>} resolves when the API has answered.
 */
export async function commitSet(s, image, next, how, moveOn = false) {
  const before = setOf(image);
  const removed = next === null ? null : leaveReview(s, image);
  applySet(s, image, next);
  const writing = s.session.writeSet(image.id, next, how);
  if (removed?.wasCurrent) {
    openAt(s, removed.index);
  } else if (moveOn) {
    advance(s);
  }
  const outcome = await writing;
  if (s.signal.aborted) {
    return;
  }
  if (outcome.status === "ok") {
    const item = s.queue.indexOfId(image.id) === -1 ? null : image.label;
    if (item) {
      s.queue.setLabel(image.id, { ...item, rev: outcome.label.rev, source: outcome.label.source ?? item.source });
    }
    if (removed) {
      sayLeft(s, image.id, next);  // the image left the review: the same toast with Undo as an answer
    }
    paintCurrent(s);
    return;
  }
  if (removed) {
    s.answered.delete(image.id);
    s.queue.select(s.queue.restore({ ...image, label: null }, removed.index));
  }
  if (outcome.status === "conflict") {
    const current = setOfLabel(outcome.current);
    s.queue.setLabel(image.id, labelOf(current, outcome.current.source ?? "human", outcome.current.rev));
    goTo(s, image.id);
    s.picker.setCurrent(current ?? []);
    showToast(t("ui.label.multi.conflict"), { kind: "error", plain: true });
  } else {
    applySet(s, image, before);
    goTo(s, image.id);
    s.retryLast = () => commitSet(s, image, next, how);
  }
  paintCurrent(s);
  refreshSummary(s);
}

/**
 * Give the classes the suggestion on screen offers for an image, when it offers some.
 * @param {Object} s - the state of the editor.
 * @param {Object} image - the image.
 * @returns {string[]} the class ids of the suggested set (none without a suggestion of this image).
 */
function suggestedSet(s, image) {
  const open = s.openSuggestion?.image_id === image.id ? s.openSuggestion : null;
  return (open?.classes ?? []).map((row) => row.class_id).filter((id) => s.byId.has(id));
}

/**
 * Add a class to the classes of the image on screen, or take it out when the image has it; an image with no label
 * starts from the classes its suggestion offers.
 * @param {Object} s - the state of the editor.
 * @param {{id: string}} item - the class.
 * @param {"click"|"key"} how - with the pointer or with a key.
 */
export function toggleClass(s, item, how) {
  const image = s.queue.current();
  if (!image) {
    return;
  }
  s.recent = pushRecent(s.project.id, item.id);
  s.picker.setRecent(s.recent);
  const now = setOf(image) ?? suggestedSet(s, image);
  const next = now.includes(item.id) ? now.filter((id) => id !== item.id) : [...now, item.id];
  commitSet(s, image, next, how);
}

/**
 * Label the image on screen "none of these" (labeled with none of the classes); on an image that already is, nothing
 * changes (Clear takes the label off).
 * @param {Object} s - the state of the editor.
 * @param {"click"|"key"} how - with the pointer or with a key.
 */
export function markNone(s, how) {
  const image = s.queue.current();
  if (!image) {
    return;
  }
  if (sameSet(setOf(image), [])) {
    if (s.autoAdvance) {
      advance(s);
    }
    return;
  }
  commitSet(s, image, [], how, s.autoAdvance);
}

/**
 * Take a label read from the API for an image of the queue: when its classes are not what the queue shows, show them.
 * @param {Object} s - the state of the editor.
 * @param {Object} image - the image of the queue.
 * @param {Object} info - the label read (see `label-session.js`).
 * @returns {boolean} true when it changed.
 */
export function takeSet(s, image, info) {
  const read = setOfLabel(info);
  if (sameSet(read, setOf(image))) {
    return false;
  }
  s.queue.setLabel(image.id, labelOf(read, info.source ?? "human", info.rev));
  if (s.queue.current()?.id === image.id) {
    s.picker.setCurrent(read ?? []);
  }
  return true;
}

/**
 * Show a change of the classes of an image that Undo took back or Redo made again.
 * @param {Object} s - the state of the editor.
 * @param {Object} outcome - the outcome (`imageId`, `classes`, `label`).
 * @param {boolean} undone - true for Undo, false for Redo.
 */
export function setRedrawn(s, outcome, undone) {
  const back = s.answered.get(outcome.imageId);
  const missing = s.queue.indexOfId(outcome.imageId) === -1;
  if (back && missing && s.filter.kind === "review" && outcome.classes === null && undone) {
    s.answered.delete(outcome.imageId);
    s.queue.select(s.queue.restore({ ...back.image, label: null, suggestion: back.suggestion }, back.index ?? 0));
  } else if (!missing && !undone && s.filter.kind === "review") {
    const removed = s.queue.remove(outcome.imageId);  // labelled again: it leaves the review again
    const suggestion = removed.image.suggestion ?? null;
    s.answered.set(outcome.imageId, { image: removed.image, index: removed.index, suggestion });
    if (removed.wasCurrent) {
      openAt(s, removed.index);
    }
  } else if (!missing) {
    s.queue.setLabel(outcome.imageId, labelOf(outcome.classes, outcome.label.source ?? "human", outcome.label.rev));
    goTo(s, outcome.imageId);
    if (s.queue.current()?.id === outcome.imageId) {
      showImage(s, s.queue.index(), s.queue.current());
    }
  }
  refreshSummary(s);
  paintCurrent(s);
}

/**
 * Draw the "None of these" button of the classes panel: pressed while the image on screen is marked so.
 * @param {Object} s - the state of the editor.
 */
export function paintNone(s) {
  const button = q(s, "#label-none");
  if (!button) {
    return;
  }
  button.hidden = !s.multi;
  button.setAttribute("aria-pressed", String(sameSet(setOf(s.queue.current()), [])));
}
