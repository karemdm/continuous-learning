/**
 * What an empty list of the review says and offers, shared by the Label queue and the Data grid: one sentence and the
 * one button that helps (spec 2.3), never a stale image or a bare "No images". The sentence depends on why the list is
 * empty: no model yet, a level with none, only images kept to measure left (and none to label), everything reviewed, nothing labeled yet
 * or everything labeled.
 * @module components/review/review-empty
 */

import { formatList, formatNumber } from "../../shell/format.js";
import { t } from "../../shell/i18n.js";
import { CHECK, keepClassesInRoute, withClassIds } from "../../shell/image-filter.js";
import { levelText } from "../provenance-chip.js";
import { suggestWords } from "../suggest-new.js";

/**
 * Choose the sentence and the button of an empty list.
 * @param {Object} options - what is known.
 * @param {string} options.kind - the segment shown: "to_label", "review", "labeled" or another filter (a class).
 * @param {boolean} options.hasModel - true from the first model on.
 * @param {string|null} options.level - the level chosen under "Suggestions to review", or null.
 * @param {boolean} options.includeHeld - true when the images kept to measure are already in the list.
 * @param {Object|null} options.review - the `suggestions` block of the summary (`to_review`, `to_label`, `held_back`).
 * @param {number} options.waiting - the number of images nobody labeled.
 * @param {string|null} [options.status] - for the kind "status": the state shown (`in_progress`, `complete` or `no_object`).
 * @param {Function} [options.words] - translates a text key (`wordsFor` of `shape-words.js` says shapes, not boxes, in a
 *   segmentation type).
 * @param {{model: number}|null} [options.unseen] - the current version when it has not suggested on the images waiting for
 *   a label (`readUnseen`): the empty review then offers to suggest on them instead of saying all is reviewed.
 * @param {string[]} [options.classNames] - the names of the classes in the filter; with some, the list is empty
 *   because of them and the button shows all the classes again.
 * @returns {{text: string, label: string, next: Object|null}} the sentence, the text of the button and what the button
 *   chooses on the review filter (`{segment, level, includeReference}` as far as it changes, or `{classes: []}` to clear
 *   the classes, `{suggest: true}` to suggest on the new images), or null for "go to Learn".
 */
export function emptyList({ kind, hasModel, level, includeHeld, review, waiting, classNames = [], status = null, words = t, unseen = null }) {
  if (classNames.length > 0) {
    const segment = t(kind === "review" || kind === "to_label" || kind === "labeled" ? `ui.review.segment.${kind}` : "ui.data.filter.labeled");
    return { text: t("ui.filter.none_class", { names: formatList(classNames, "disjunction"), segment }), label: t("ui.filter.show_all_classes"), next: { classes: [] } };
  }
  if (kind === "status" && status !== null) {
    return { text: words(`ui.status.empty.${status}`), label: t("ui.status.all"), next: { status: null } };
  }
  const toLabel = { label: t("ui.review.empty.show_to_label"), next: { segment: "to_label", level: null } };
  if (kind === "review") {
    if (!hasModel) {
      return { text: t("ui.review.empty.no_model"), label: t("ui.review.empty.go_learn"), next: null };
    }
    if (level === CHECK && (review?.to_review ?? 0) > 0) {
      return { text: t("ui.review.empty.check"), label: t("ui.review.empty.all_levels"), next: { level: null } };
    }
    if (level && (review?.to_review ?? 0) > 0) {
      return { text: t("ui.review.empty.level", { level: levelText(level) }), label: t("ui.review.empty.all_levels"), next: { level: null } };
    }
    if (!includeHeld && (review?.held_back ?? 0) > 0 && (review?.to_label ?? 0) === 0) {  // images still to label come first: that is the next step
      return { text: t("ui.review.empty.held", { count: review.held_back }), label: t("ui.review.empty.include"), next: { includeReference: true } };
    }
    if (unseen && (review?.to_label ?? 0) > 0) {
      const count = review.to_label;
      return { text: t("ui.review.empty.unseen", { model: unseen.model, count, shown: formatNumber(count) }), label: suggestWords(count), next: { suggest: true } };
    }
    return { text: t("ui.review.empty.done", { count: formatNumber(review?.to_label ?? 0) }), ...toLabel };
  }
  if ((kind === "unlabeled" || kind === "to_label") && (review?.to_review ?? 0) > 0) {
    return { text: t("ui.review.empty.to_label_waiting", { count: formatNumber(review.to_review) }), label: t("ui.review.empty.show_review"), next: { segment: "review", level: null } };
  }
  if (kind === "unlabeled" || kind === "to_label") {
    return { text: t("ui.label.empty.unlabeled"), label: t("ui.label.empty.show_labeled"), next: { segment: "labeled", level: null } };
  }
  if (kind === "labeled") {
    return { text: t("ui.label.empty.labeled", { count: formatNumber(waiting) }), ...toLabel };
  }
  return { text: t("ui.data.filter.none"), ...toLabel };
}

/**
 * Take the classes out of the filter ("Show all classes" of an empty list) in the address too; the segment stays. The
 * Label and boxes editors share it.
 * @param {Object} s - the state of the editor.
 * @param {Function} refreshSummary - the editor's read of the summary (`refreshSummary(s)`).
 */
export function showAllClasses(s, refreshSummary) {
  s.classIds = [];
  s.filter = withClassIds(s.filter, []);
  keepClassesInRoute(s.filter, s.classes);
  s.filters.set(s.filter);
  s.queue.reload(s.filter);
  refreshSummary(s);
}

/**
 * Do what the button of an empty list says: learn, suggest on the new images, show all classes or choose another
 * segment. The Label and boxes editors share it.
 * @param {Object} s - the state of the editor.
 * @param {{next: Object|null}} empty - the answer of `emptyList`.
 * @param {{chooseReview: Function, refreshSummary: Function}} editor - the editor's own `chooseReview(s, next)` and
 *   `refreshSummary(s)`.
 */
export function followEmpty(s, empty, { chooseReview, refreshSummary }) {
  if (empty.next === null) {
    s.learn.button.querySelector("button")?.focus();
  } else if (empty.next.suggest) {
    void s.learn.suggest();
  } else if (empty.next.classes) {
    showAllClasses(s, refreshSummary);
  } else {
    chooseReview(s, empty.next);
  }
}
