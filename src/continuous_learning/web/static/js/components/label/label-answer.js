/**
 * Answering on the Label screen: accepting, rejecting, assigning a class, saving, conflicts, undo and redo.
 * @module components/label/label-answer
 */

import { errorText } from "../../shell/api.js";
import { formatList } from "../../shell/format.js";
import { t } from "../../shell/i18n.js";
import { pushRecent } from "../../shell/recent-classes.js";
import { dismissToastGroups, showToast } from "../../shell/toast.js";
import { ANOMALY } from "../../shell/types.js";
import { openConflict } from "../conflict-dialog.js";
import { DONT_KNOW } from "../provenance-chip.js";
import { bringBack, checkChanged, confirmCheck, isChecking, undoConfirm } from "./label-check.js";
import { reviewSegment } from "../review/review-scope.js";
import { addClass } from "./label-classes.js";
import { advance, goTo, loadSuggestion, openAt, showImage } from "./label-nav.js";
import { applySet, commitSet, setRedrawn, takeSet, toggleClass } from "./label-multi.js";
import { hiddenHeld, isHeld, paintCurrent, showEnd } from "./label-paint.js";
import { batchUndone, refreshSummary, scheduleSummary, shiftReview } from "./label-review.js";
import { ANSWER_TOASTS, UNDO_TOAST_MS } from "./label-config.js";
import { q } from "./label-state.js";

/**
 * Tell whether Enter or A can accept the suggestion on screen: it names a class, and nobody labeled the image.
 * @param {Object} s - the state of the editor.
 * @returns {boolean} true when there is a suggestion to accept.
 */
export function canAccept(s) {
  return hasSuggestion(s) && s.openSuggestion.level !== DONT_KNOW && s.byId.has(s.openSuggestion.class_id);
}

/**
 * Tell whether the suggestion on screen can be answered: there is one, shown, and nobody labeled the image.
 * @param {Object} s - the state of the editor.
 * @returns {boolean} true when there is a suggestion to answer.
 */
export function hasSuggestion(s) {
  const image = s.queue.current();
  return Boolean(image && !image.label && s.openSuggestion?.image_id === image.id && !hiddenHeld(s, image));
}

/**
 * Tell whether X can reject the suggestion on screen: it offers a class (a "Don't know" offers none, so there is
 * nothing to reject; the server refuses it too).
 * @param {Object} s - the state of the editor.
 * @returns {boolean} true when there is a suggestion with a class to reject.
 */
function canReject(s) {
  return hasSuggestion(s) && s.openSuggestion.level !== DONT_KNOW;
}

/**
 * Tell whether, in the suggestions to review, the suggestion of the image on screen is still being read (a key
 * pressed then has nothing to act on).
 * @param {Object} s - the state of the editor.
 * @returns {boolean} true while it loads.
 */
export function suggestionLoading(s) {
  const image = s.queue.current();
  return Boolean(image && !image.label && s.loadingSuggestion === image.id && reviewSegment(s.filter) === "review");
}

/**
 * Accept the suggestion on screen as it is: it becomes a label, `confirmed`, and the next image opens (with several
 * classes per image, the image gets every class it suggests). While the suggestion is still being read nothing is
 * accepted (the person has not seen it) and a toast says to wait.
 * @param {Object} s - the state of the editor.
 */
export function accept(s) {
  if (canAccept(s)) {
    answer(s, s.queue.current(), "accept", s.openSuggestion.class_id);
  } else if (suggestionLoading(s)) {
    showToast(t("ui.review.wait_suggestion"), { plain: true, group: "answer" });
  } else {
    sayDontKnow(s);
  }
}

/**
 * Say, when A, Enter or X is pressed on a "Don't know", that it has no class to accept or reject and how to give one
 * (the keys never fall into the class search).
 * @param {Object} s - the state of the editor.
 */
function sayDontKnow(s) {
  if (hasSuggestion(s) && s.openSuggestion.level === DONT_KNOW) {
    showToast(t("ui.review.dont_know_keys"), { plain: true, group: "answer" });
  }
}

/**
 * Give the class a wrong suggestion of an anomaly type with two classes stands for: the other one (a part that is
 * not Normal has the defect, and the other way round).
 * @param {Object} s - the state of the editor.
 * @returns {Object|null} the other class, or null when the project is not an anomaly type with two classes or
 *   there is no suggestion on screen.
 */
export function otherSide(s) {
  const shown = s.openSuggestion?.class_id;
  if (s.project.type !== ANOMALY || s.byId.size !== 2 || !s.byId.has(shown)) {
    return null;
  }
  return [...s.byId.values()].find((item) => item.id !== shown) ?? null;
}

/**
 * Reject the suggestion on screen. In an anomaly type with two classes the image takes the other class at once
 * ("It is Defect"); otherwise it goes back to "To label" (a reject is never a negative example).
 * @param {Object} s - the state of the editor.
 */
export function reject(s) {
  const other = canReject(s) ? otherSide(s) : null;
  if (other) {
    answer(s, s.queue.current(), "correct", other.id);
  } else {
    sendToLabel(s);
  }
}

/**
 * Reject the suggestion on screen without a class: the image goes back to "To label".
 * @param {Object} s - the state of the editor.
 */
export function sendToLabel(s) {
  if (canReject(s)) {
    answer(s, s.queue.current(), "reject", null);
  } else {
    sayDontKnow(s);
  }
}

/**
 * Take one class out of the suggested set on screen (several classes per image): the suggestion stays without it,
 * the next learning skips it on this image, and Undo gives the set back.
 * @param {Object} s - the state of the editor.
 * @param {string} classId - the class to take out.
 * @returns {Promise<void>} resolves when the suggestion is drawn again.
 */
export async function rejectClass(s, classId) {
  if (!s.multi || !canReject(s)) {
    return;
  }
  const image = s.queue.current();
  const outcome = await s.session.answer(image.id, "reject", classId, s.openSuggestion.run ?? null);
  if (s.signal.aborted) {
    return;
  }
  if (outcome.status === "changed") {
    changedUnder(s, image, "reject", outcome.model);
    return;
  }
  if (outcome.status === "conflict") {
    s.queue.setLabel(image.id, queueLabel(s, outcome.current));  // the classes the other tab saved
    s.suggestions.forget(image.id);
    if (s.queue.current()?.id === image.id) {
      s.picker.setCurrent(outcome.current.classes);
      await loadSuggestion(s, image);
    }
    showToast(t("ui.label.multi.conflict"), { kind: "error", plain: true });
    return;
  }
  if (outcome.status !== "ok") {
    showToast(t("ui.review.not_saved"), { kind: "error", plain: true });
    return;
  }
  s.suggestions.forget(image.id);
  if (s.queue.current()?.id === image.id) {
    await loadSuggestion(s, image);
  }
  const name = s.byId.get(classId)?.name ?? classId;
  showToast(t("ui.review.rejected_one", { name }), { kind: "ok", plain: true, group: ANSWER_TOASTS, actionLabel: t("ui.label.undo"), onAction: () => undoOf(s, image.id), timeout: UNDO_TOAST_MS });
  scheduleSummary(s);
}

/**
 * Give the classes the suggestion on screen offers: its set with several classes per image (empty for "None of
 * these"), else its class.
 * @param {Object} s - the state of the editor.
 * @returns {string[]} the class ids (none for a "Don't know").
 */
function offeredClasses(s) {
  const set = s.openSuggestion.classes;
  return s.multi && Array.isArray(set) ? set.map((row) => row.class_id) : [s.openSuggestion.class_id].filter(Boolean);
}

/**
 * Turn a label the API answered into the label the queue keeps (with its set of classes when an image can have
 * several).
 * @param {Object} s - the state of the editor.
 * @param {Object} label - the label (`classId`, `classes`, `source`, `rev`).
 * @returns {Object} the label.
 */
function queueLabel(s, label) {
  const item = { class_id: label.classId, source: label.source ?? "human", rev: label.rev };
  return s.multi ? { ...item, classes: label.classes ?? [] } : item;
}

/**
 * Say what an answer did, with Undo (U or Ctrl+Z).
 * @param {Object} s - the state of the editor.
 * @param {string} imageId - the image answered.
 * @param {"accept"|"correct"|"reject"} action - the answer.
 * @param {string|null} classId - the class it gave, or null for a reject.
 * @param {boolean} held - true when the image was kept to measure (it left the measure).
 * @param {string[]} [shown] - the classes the suggestion offered (all of them are given by an accept with several
 *   classes per image; the next learning skips them here after a reject).
 */
function sayAnswered(s, imageId, action, classId, held, shown = []) {
  const names = shown.filter((id) => s.byId.has(id)).map((id) => s.byId.get(id).name);
  const one = classId ? (s.byId.get(classId)?.name ?? classId) : "";
  const set = names.length > 0 ? formatList(names) : t("ui.label.none_of_these");
  const name = action === "accept" && s.multi ? set : one;
  const refused = names.length > 0 ? t("ui.review.rejected_class", { name: formatList(names) }) : t("ui.review.rejected");
  const said = { accept: t("ui.review.accepted", { name }), correct: t("ui.review.corrected", { name }), reject: refused }[action];
  const text = held && action !== "reject" ? `${said} ${t("ui.review.left_measure")}` : said;
  showToast(text, { kind: "ok", plain: true, group: ANSWER_TOASTS, actionLabel: t("ui.label.undo"), onAction: () => undoOf(s, imageId), timeout: UNDO_TOAST_MS });
}

/**
 * Answer the suggestion of an image: in "Suggestions to review" the image leaves the list at once and the next one
 * opens; the write follows, and a failed one puts the image back at its place.
 * @param {Object} s - the state of the editor.
 * @param {Object} image - the image of the queue.
 * @param {"accept"|"correct"|"reject"} action - the answer.
 * @param {string|null} classId - the class (the suggested one for accept, another for correct, null for reject).
 * @returns {Promise<void>} resolves when the API has answered.
 */
async function answer(s, image, action, classId) {
  const level = s.openSuggestion?.level ?? image.suggestion?.level ?? null;
  const run = s.openSuggestion?.image_id === image.id ? (s.openSuggestion.run ?? null) : null;
  const shown = s.openSuggestion?.image_id === image.id ? offeredClasses(s) : [];
  const held = isHeld(s, image);
  const suggestion = image.suggestion ?? null;
  const removed = s.filter.kind === "review" ? s.queue.remove(image.id) : null;
  if (action === "accept" && s.multi) {
    applySet(s, image, shown.filter((id) => s.byId.has(id)), "confirmed");  // every class it suggests
  } else if (action !== "reject") {
    apply(s, image, classId, action === "accept" ? "confirmed" : "corrected");
  } else if (!removed) {
    s.queue.update(image.id, { suggestion: null });
  }
  shiftReview(s, level, action === "reject" ? "to_label" : "labeled", -1);
  s.suggestions.forget(image.id);
  s.openSuggestion = null;
  s.answered.set(image.id, { image, index: removed?.index ?? null, suggestion, action });
  const writing = s.session.answer(image.id, action, classId, run);  // "Saving" belongs to this image, not the next
  if (removed?.wasCurrent) {
    openAt(s, removed.index);
  } else if (!removed && s.autoAdvance) {
    advance(s);
  } else {
    paintCurrent(s);
  }
  const outcome = await writing;
  if (s.signal.aborted) {
    return;
  }
  if (outcome.status === "ok") {
    if (!removed && (outcome.label.classId !== null || outcome.label.complete)) {
      s.queue.setLabel(image.id, queueLabel(s, outcome.label));
    }
    sayAnswered(s, image.id, action, classId, held, shown);
    scheduleSummary(s);
    return;
  }
  s.answered.delete(image.id);
  if (outcome.status === "conflict") {
    tookTheirs(s, image, removed, suggestion, outcome.current);
    return;
  }
  if (removed) {
    s.queue.select(s.queue.restore({ ...image, label: null, suggestion }, removed.index));
  } else {
    s.queue.update(image.id, { label: null, suggestion });
    goTo(s, image.id);
  }
  refreshSummary(s);
  if (outcome.status === "changed") {
    changedUnder(s, image, action, outcome.model);
  } else {
    showToast(t("ui.review.not_saved"), { kind: "error", plain: true, actionLabel: t("ui.retry"), onAction: () => answer(s, s.queue.current() ?? image, action, classId) });
  }
}

/**
 * Show what another tab saved first for an image this tab answered too: nothing of this tab was written, the image
 * opens with the label that is there now and the toast names it; with no label there it is back at its place, with
 * its suggestion, to decide again.
 * @param {Object} s - the state of the editor.
 * @param {Object} image - the image answered.
 * @param {{index: number}|null} removed - its place, when it left the review list.
 * @param {Object|null} suggestion - the suggestion it had.
 * @param {Object} current - the label that is there now (`classId`, `classes`, `complete`, `source`, `rev`).
 */
function tookTheirs(s, image, removed, suggestion, current) {
  const labeled = current.classes.length > 0 || current.complete;
  const label = labeled ? queueLabel(s, current) : null;
  const kept = labeled ? null : suggestion;
  if (removed) {
    s.queue.select(s.queue.restore({ ...image, label, suggestion: kept }, removed.index));
  } else {
    s.queue.update(image.id, { label, suggestion: kept });
    goTo(s, image.id);
  }
  s.picker.setCurrent(s.multi ? current.classes : current.classId);
  paintCurrent(s);
  refreshSummary(s);
  const names = current.classes.map((id) => s.byId.get(id)?.name ?? id);
  const name = names.length > 0 ? formatList(names) : t("ui.label.none_of_these");
  const text = labeled ? t("ui.label.answer.conflict", { name }) : t("ui.label.answer.conflict_open");
  showToast(text, { kind: "error", plain: true });
}

/**
 * Say that an answer was refused because a newer version replaced the suggestion: nothing was stored, the strip is
 * drawn again with the new suggestion and the focus goes back to the button the person pressed.
 * @param {Object} s - the state of the editor.
 * @param {Object} image - the image answered (back at its place).
 * @param {"accept"|"correct"|"reject"} action - the answer refused.
 * @param {number|null} model - the version the suggestion comes from now.
 * @returns {Promise<void>} resolves when the new suggestion is drawn.
 */
async function changedUnder(s, image, action, model) {
  showToast(t("error.suggestion_changed", { model: model ?? "" }), { kind: "error", plain: true });
  if (model !== null && model !== s.loadedModel) {
    s.reviewFilter.setNewer(model);
  }
  s.suggestions.forget(image.id);
  await loadSuggestion(s, image);
  const wanted = action === "accept" ? ".answer-buttons .btn-primary" : ".answer-buttons .btn:last-child";
  q(s, `#label-current ${wanted}`)?.focus();
}

/**
 * Ask what to do when someone else labelled the image first, in plain words.
 * @param {Object} s - the state of the editor.
 * @param {Object} image - the image.
 * @param {string|null} wanted - the class the person chose (null: they wanted to clear the label).
 * @param {{classId: string|null}} current - the label that is there now.
 */
function askConflict(s, image, wanted, current) {
  const mine = wanted === null ? null : s.byId.get(wanted)?.name;
  const theirs = current.classId === null ? null : (s.byId.get(current.classId)?.name ?? current.classId);
  let key = "ui.label.conflict.body";
  if (wanted === null) {
    key = "ui.label.conflict.body_clear";
  } else if (theirs === null) {
    key = "ui.label.conflict.body_cleared";
  }
  const overwrite = wanted === null ? t("ui.label.conflict.overwrite_clear") : t("ui.label.conflict.overwrite", { name: mine });
  openConflict({
    title: t("ui.label.conflict.title"),
    text: t(key, { mine: mine ?? "", theirs: theirs ?? "" }),
    keepTheirs: theirs === null ? t("ui.label.conflict.keep_none") : t("ui.label.conflict.keep", { name: theirs }),
    keepMine: overwrite,
    onKeepMine: () => commit(s, image, wanted, false),
  });
}

/**
 * Save the class of an image, drawn at once, and correct the screen from what the API answers.
 * @param {Object} s - the state of the editor.
 * @param {Object} image - the image.
 * @param {string|null} classId - the class, or null to clear the label.
 * @param {boolean} [moveOn=false] - open the next image right away (auto-advance).
 * @param {"human"|"corrected"|"confirmed"} [source] - how the person decided (see `assign`).
 * @param {"click"|"key"|null} [how] - how the person picked the class, kept with the label.
 * @returns {Promise<void>} resolves when the API has answered.
 */
async function commit(s, image, classId, moveOn = false, source = "human", how = null) {
  const before = image.label?.class_id ?? null;
  apply(s, image, classId, source);
  const writing = s.session.write(image.id, classId, source, how);  // it starts now, so the next image does not show it
  if (moveOn) {
    advance(s);
  }
  const outcome = await writing;
  if (s.signal.aborted) {
    return;
  }
  if (outcome.status === "ok") {
    const item = image.label;
    if (item) {
      s.queue.setLabel(image.id, { ...item, rev: outcome.label.rev, source: outcome.label.source ?? item.source });
    }
    if (before !== null && classId !== null && outcome.before !== null && outcome.before !== classId) {
      sayChanged(s, image.id, outcome.before, classId);  // a class a person had given was replaced: say it, with Undo
    }
    paintCurrent(s);
    if (classId !== null) {
      checkChanged(s, image);  // "Check labels": the class the person changed is the one checked
    }
  } else if (outcome.status === "conflict") {
    s.queue.setLabel(image.id, outcome.current.classId === null ? null : { class_id: outcome.current.classId, source: outcome.current.source, rev: outcome.current.rev });
    goTo(s, image.id);
    s.picker.setCurrent(outcome.current.classId);
    paintCurrent(s);
    refreshSummary(s);
    askConflict(s, image, classId, outcome.current);
  } else if (outcome.error?.code === "image_not_found") {
    dropGone(s, image, outcome.error);
  } else {
    apply(s, image, before);
    goTo(s, image.id);
    s.retryLast = () => commit(s, image, classId, false, source, how);
  }
}

/**
 * The image was removed elsewhere while it was open: say so in a message that is read whole, take it out of the list
 * and open the next one (a retry could never save it).
 * @param {Object} s - the state of the editor.
 * @param {Object} image - the image that is gone.
 * @param {Error} error - the answer of the API.
 */
function dropGone(s, image, error) {
  showToast(errorText(error), { kind: "error", plain: true, timeout: 10000 });
  const removed = s.queue.remove(image.id);
  if (removed?.wasCurrent) {
    openAt(s, removed.index);
  }
  q(s, "#label-save").hidden = true;
  refreshSummary(s);
}

/**
 * Label the image on screen with a class (the picker, the number keys and the recent row all end here).
 * @param {Object} s - the state of the editor.
 * @param {{id: string}} item - the class.
 * @param {"click"|"key"} [how] - with the pointer or with a key.
 */
export function assign(s, item, how = "click") {
  const image = s.queue.current();
  if (!image) {
    return;
  }
  if (s.multi) {
    toggleClass(s, item, how);  // several classes per image: the class is added or taken out
    return;
  }
  s.recent = pushRecent(s.project.id, item.id);
  s.picker.setRecent(s.recent);
  if (image.label?.class_id === item.id) {
    if (isChecking(s)) {
      confirmCheck(s);  // "Check labels": the same class again confirms it
      return;
    }
    if (s.autoAdvance) {
      advance(s);
    }
    return;
  }
  if (canAccept(s)) {
    answer(s, image, s.openSuggestion.class_id === item.id ? "accept" : "correct", item.id);  // a class over a suggestion
    return;
  }
  if (s.filter.kind === "review" && !image.label) {
    // Don't know, or a suggestion still hidden: a plain label by the person, and the image leaves the review
    const removed = s.queue.remove(image.id);
    s.answered.set(image.id, { image, index: removed?.index ?? null, suggestion: image.suggestion ?? null });
    shiftReview(s, image.suggestion?.level ?? null, "labeled", -1);
    apply(s, image, item.id, "human");
    if (removed?.wasCurrent) {
      openAt(s, removed.index);
    }
    s.session.write(image.id, item.id, "human", how).then((outcome) => {
      if (outcome.status === "ok" && !s.signal.aborted) {
        sayAnswered(s, image.id, "correct", item.id, false);  // the image left the review: Undo as after an answer
      } else if (removed && !s.signal.aborted) {
        s.queue.select(s.queue.restore({ ...image, label: null }, removed.index));
        refreshSummary(s);
      }
    });
    return;
  }
  commit(s, image, item.id, s.autoAdvance, "human", how);
}

/**
 * Give the name of a class for a sentence (its id when the class is gone).
 * @param {Object} s - the state of the editor.
 * @param {string} classId - the class id.
 * @returns {string} the name.
 */
function nameOf(s, classId) {
  return s.byId.get(classId)?.name ?? classId;
}

/**
 * Say that this screen replaced a class a person had given, with Undo.
 * @param {Object} s - the state of the editor.
 * @param {string} imageId - the image.
 * @param {string} from - the class it had.
 * @param {string} to - the class it has now.
 */
function sayChanged(s, imageId, from, to) {
  showToast(t("ui.label.changed", { from: nameOf(s, from), to: nameOf(s, to) }), { kind: "info", group: ANSWER_TOASTS, actionLabel: t("ui.label.undo"), onAction: () => undoOf(s, imageId), timeout: UNDO_TOAST_MS });
}

/**
 * Warn that the label of an image changed while this screen did not touch it (another tab, a batch in Data), and
 * offer to put the class back (the button names that class). The warning stays until it is closed.
 * @param {Object} s - the state of the editor.
 * @param {Object} image - the image of the queue.
 * @param {string} from - the class the screen knew.
 * @param {string} to - the class it has now.
 */
function warnChanged(s, image, from, to) {
  showToast(t("ui.label.changed_elsewhere", { from: nameOf(s, from), to: nameOf(s, to) }), {
    kind: "warn",
    timeout: 0,
    actionLabel: t("ui.label.changed_elsewhere_back", { name: nameOf(s, from) }),
    onAction: () => commit(s, image, from, false, "human", "click"),
  });
}

/**
 * Take a label read from the API for an image of the queue: when it is not what the queue shows, show it and,
 * when a class a person had given was replaced, warn.
 * @param {Object} s - the state of the editor.
 * @param {Object} image - the image of the queue.
 * @param {{classId: string|null, source: string|null, rev: number}} info - the label read.
 * @returns {boolean} true when it changed.
 */
export function takeLabel(s, image, info) {
  if (s.multi) {
    return takeSet(s, image, info);
  }
  const shown = image.label?.class_id ?? null;
  if (info.classId === shown) {
    return false;
  }
  s.queue.setLabel(image.id, info.classId === null ? null : { class_id: info.classId, source: info.source, rev: info.rev });
  if (shown !== null && info.classId !== null) {
    warnChanged(s, image, shown, info.classId);
  }
  return true;
}

/**
 * Take the label off the image on screen (it can be undone).
 * @param {Object} s - the state of the editor.
 */
export function clearLabel(s) {
  const image = s.queue.current();
  if (image?.label && s.multi) {
    commitSet(s, image, null, null);
  } else if (image?.label) {
    commit(s, image, null, false);
  }
}

/**
 * The Undo of the message of a change: takes it back while it is still the last change. A message stays a few
 * seconds; once its change was undone another way or a newer change came, its Undo leaves the others alone.
 * @param {Object} s - the state of the editor.
 * @param {string} imageId - the image the message is about.
 */
export function undoOf(s, imageId) {
  if (s.session.lastImageId() === imageId) {
    undo(s);
  }
}

/**
 * Undo the last change made on this screen and show the image it touched. The messages of the changes close: what
 * they offer to take back is no longer the last change.
 * @param {Object} s - the state of the editor.
 */
export async function undo(s) {
  dismissToastGroups([ANSWER_TOASTS]);
  const outcome = await s.session.undo();
  if (s.signal.aborted) {
    return;
  }
  if (outcome === null) {
    showToast(t("ui.label.undo.nothing"));
    return;
  }
  if (outcome.batch) {
    batchUndone(s, outcome);
    return;
  }
  if (outcome.check) {
    await undoConfirm(s, outcome.check);
    return;
  }
  if (outcome.status === "ok" && outcome.classes !== undefined) {
    setRedrawn(s, outcome, true);
    showToast(t("ui.label.undo.done"), { kind: "ok" });
    return;
  }
  if (outcome.status === "ok" && outcome.review) {
    const back = s.answered.get(outcome.imageId);
    s.answered.delete(outcome.imageId);
    s.suggestions.forget(outcome.imageId);
    if (back && s.filter.kind === "review" && s.queue.indexOfId(outcome.imageId) === -1) {
      // a label took the image out of the measure, and undo cannot give that back
      const reference = back.image.reference && back.action !== "reject" ? { ...back.image.reference, seen: true } : back.image.reference;
      s.queue.select(s.queue.restore({ ...back.image, label: null, suggestion: back.suggestion, reference }, back.index ?? 0));
    } else {
      s.queue.update(outcome.imageId, { label: null, ...(back ? { suggestion: back.suggestion } : {}) });  // one class taken out: no answer kept
      goTo(s, outcome.imageId);
      if (s.queue.current()?.id === outcome.imageId) {
        showImage(s, s.queue.index(), s.queue.current());
      }
    }
    showToast(t("ui.label.undo.done"), { kind: "ok" });
    refreshSummary(s);
  } else if (outcome.status === "ok") {
    const back = s.answered.get(outcome.imageId);
    s.answered.delete(outcome.imageId);
    if (back && s.filter.kind === "review" && outcome.classId === null && s.queue.indexOfId(outcome.imageId) === -1) {
      s.queue.restore({ ...back.image, label: null, suggestion: back.suggestion }, back.index ?? 0);
    }
    bringBack(s, outcome.imageId);  // "Check labels": the class change checked it, so it left the walk
    s.queue.setLabel(outcome.imageId, outcome.classId === null ? null : { class_id: outcome.classId, source: outcome.label.source ?? "human", rev: outcome.label.rev });
    goTo(s, outcome.imageId);
    showToast(t("ui.label.undo.done"), { kind: "ok" });
    refreshSummary(s);
  } else if (outcome.status === "conflict") {
    goTo(s, outcome.imageId);
    refreshSummary(s);
    showToast(t("ui.label.undo.conflict"), { kind: "error" });
  } else {
    showToast(t("ui.label.undo.failed", { reason: errorText(outcome.error) }), { kind: "error" });
  }
  paintCurrent(s);
}

/**
 * Redo the last change Undo took back and show the image it touched.
 * @param {Object} s - the state of the editor.
 */
export async function redo(s) {
  const outcome = await s.session.redo();
  if (s.signal.aborted) {
    return;
  }
  if (outcome === null) {
    showToast(t("ui.boxes.redo_nothing"));
    return;
  }
  if (outcome.status === "ok" && outcome.classes !== undefined) {
    setRedrawn(s, outcome, false);
    showToast(t("ui.boxes.redo_done"), { kind: "ok" });
  } else if (outcome.status === "ok") {
    redone(s, outcome);
    showToast(t("ui.boxes.redo_done"), { kind: "ok" });
  } else if (outcome.status === "conflict") {
    goTo(s, outcome.imageId);
    showToast(t("ui.label.redo.conflict"), { kind: "error" });
  } else if (outcome.status === "changed") {
    showToast(t("error.suggestion_changed", { model: outcome.model ?? "" }), { kind: "error", plain: true });
  } else {
    showToast(t("ui.label.redo.failed", { reason: errorText(outcome.error) }), { kind: "error" });
  }
  refreshSummary(s);
  paintCurrent(s);
}

/**
 * Show a change made again: in "Suggestions to review" an image that left the list when it was answered leaves it
 * again, elsewhere its label and suggestion are drawn as the answer left them.
 * @param {Object} s - the state of the editor.
 * @param {Object} outcome - the outcome of the redo (`imageId`, `label`, `before`, `review` and `oneClass`).
 */
function redone(s, outcome) {
  const { imageId, label } = outcome;
  const leaves = s.filter.kind === "review" && !outcome.oneClass && (outcome.review || outcome.before === null);
  if (leaves && s.queue.indexOfId(imageId) !== -1) {
    const removed = s.queue.remove(imageId);
    s.answered.set(imageId, { image: removed.image, index: removed.index, suggestion: removed.image.suggestion ?? null });
    s.suggestions.forget(imageId);
    if (removed.wasCurrent) {
      openAt(s, removed.index);
    }
    return;
  }
  if (outcome.review) {
    s.suggestions.forget(imageId);
  }
  if (outcome.review && !outcome.oneClass) {
    s.queue.update(imageId, { suggestion: null });
  }
  s.queue.setLabel(imageId, label.classId === null ? null : queueLabel(s, label));
  goTo(s, imageId);
  if (s.queue.current()?.id === imageId) {
    showImage(s, s.queue.index(), s.queue.current());
  }
}

/**
 * Change the label shown for an image everywhere (strip, counts, current strip, picker), before the API answers.
 * @param {Object} s - the state of the editor.
 * @param {Object} image - the image of the queue.
 * @param {string|null} classId - the new class, or null for none.
 * @param {string} [source] - how the person decided (`human`, `corrected` or `confirmed`).
 */
function apply(s, image, classId, source = "human") {
  const before = image.label?.class_id ?? null;
  if (before === classId) {
    return;
  }
  const counts = { ...s.summary.per_class };
  if (before !== null) {
    counts[before] = Math.max(0, (counts[before] ?? 0) - 1);
  }
  if (classId !== null) {
    counts[classId] = (counts[classId] ?? 0) + 1;
  }
  const labeled = s.summary.labeled + (classId !== null ? 1 : 0) - (before !== null ? 1 : 0);
  s.summary = { ...s.summary, per_class: counts, labeled, unlabeled: s.summary.total_images - labeled };
  image.checked_at = null;  // a new label is not checked yet (the server drops the old check)
  s.queue.setLabel(image.id, classId === null ? null : { class_id: classId, source, rev: s.session.cached(image.id)?.rev ?? 0 });
  s.progress.update(s.summary);
  s.picker.setCounts(counts);
  if (s.endNote) {
    showEnd(s);
  }
  if (s.queue.current()?.id === image.id) {
    s.picker.setCurrent(classId);
    paintCurrent(s);
  }
}

/**
 * Make a class from a name typed in the picker, add it to every list on the screen and give it to the image.
 * @param {Object} s - the state of the editor.
 * @param {string} name - the name typed.
 * @returns {Promise<void>} resolves when the class exists; rejects with the refusal of the API.
 */
export async function createClass(s, name) {
  assign(s, await addClass(s, name), "key");
}
