/**
 * The changes the person makes to the labels of the image on screen in the box Label screen: complete, not here, undo and redo, the change of the boxes and the counters that follow it.
 * @module components/boxes/box-marks
 */

import { openDialog } from "../../shell/dialog.js";
import { t } from "../../shell/i18n.js";
import { busy, hold } from "../../shell/in-flight.js";
import { readSetting, writeSetting } from "../../shell/store.js";
import { showToast } from "../../shell/toast.js";
import { completeBlocker } from "./box-keys.js";
import { openConflict } from "../conflict-dialog.js";
import { changesOf } from "./box-merge.js";
import { countLater } from "../geometry-filter.js";
import { readIssues } from "../geometry-strip.js";
import { undoLastCheck } from "../label/label-check.js";
import { UNDO_TOAST_MS } from "../label/label-config.js";
import { keepCopy, noteSource, undoCopy } from "./box-copy.js";
import { refreshSummary } from "./box-data.js";
import { framePixels } from "./box-editor-view.js";
import { announce, currentState, paintCurrent, paintHelp, paintShapes } from "./box-paint.js";
import { HELP_NOTE, isLabeled, SUMMARY_DELAY_MS, UNDO_GROUP } from "./box-state.js";

/** The key of Mark complete and Ctrl+Enter in the guard of `in-flight.js`. */
const COMPLETE_KEY = "mark-complete";

/**
 * Change the marks of the image on screen (complete, absent) as one undoable change, and save it.
 * @param {Object} s - the state of the screen (`createState`).
 * @param {{complete?: boolean, absent?: string[]}} change - the marks to set.
 * @returns {boolean} true when the image was changed.
 */
export function changeMarks(s, change) {
  const image = s.queue.current();
  const state = currentState(s);
  if (!state) {
    return false;
  }
  keepCopy(s);  // a mark on the image confirms the boxes copied onto it
  const next = { ...state, boxes: s.editor.boxes(), ...change };
  recount(s, state, next);
  uncheck(s, image.id);
  s.session.change(image.id, next);
  s.queue.setBoxes(image.id, { boxes: next.boxes.length, complete: next.complete, status: next.status });
  paintShapes(s);
  paintCurrent(s);
  return true;
}

/**
 * Mark the image on screen complete, or take the mark off (Ctrl+Enter or the button).
 * @param {Object} s - the state of the screen (`createState`).
 * @param {boolean} [empty=false] - true for Ctrl+Enter; a toast offers Undo (always for an image with no boxes or kept to
 *   measure).
 */
export function toggleComplete(s, empty = false) {
  const state = currentState(s);
  if (!state || busy(COMPLETE_KEY)) {  // a second press right after moving on would mark the next image
    return;
  }
  const complete = !state.complete;
  const tally = { ...s.review.tally(), acceptable: s.review.acceptable() };
  const blocker = completeBlocker(complete, tally);
  if (blocker === "likely") {
    askAcceptRest(s, tally.total);
    return;
  }
  if (blocker !== null) {
    // a suggestion nobody answered contradicts "nothing else here": answer it first (it stays in To review otherwise)
    showToast(s.say(`ui.boxes.complete.pending.${blocker}`, { count: tally.total }), { kind: "error", plain: true, group: "complete-pending" });
    return;
  }
  const held = s.queue.current()?.reference;
  const wasHeld = Boolean(held && !held.seen);  // kept to measure, in any list: marking it leaves the measure
  changeMarks(s, { complete });
  announce(s, t(complete ? "ui.boxes.complete.done" : "ui.boxes.complete.undone"));
  if (complete) {
    showHelpOnce(s);
    if (empty || wasHeld || state.boxes.length === 0) {  // an image with nothing to find: Undo for a slip
      const imageId = s.queue.current().id;
      showToast(t(wasHeld ? "ui.boxes.complete.done_held" : "ui.boxes.complete.done"), { kind: "ok", plain: true, actionLabel: t("ui.label.undo"), onAction: () => undoOn(s, imageId), timeout: UNDO_TOAST_MS, group: UNDO_GROUP });
    }
    if (s.autoAdvance) {
      hold(COMPLETE_KEY);
      s.markedId = s.queue.current().id;
      s.queue.move(1);
    }
  }
}

/**
 * Ask before marking complete an image whose suggestions still wait, when every one of them is a Likely one on
 * screen: one button accepts them and marks the image; Close goes back to answer them one by one.
 * @param {Object} s - the state of the screen (`createState`).
 * @param {number} count - how many suggestions wait.
 */
function askAcceptRest(s, count) {
  const imageId = s.queue.current().id;
  openDialog({
    title: s.say("ui.boxes.complete.rest.title", { count }),
    body: s.say("ui.boxes.complete.rest.body", { count }),
    actions: [
      { label: s.say("ui.boxes.complete.rest.confirm", { count }), kind: "primary", onClick: () => acceptRest(s, imageId) },
    ],
  });
}

/**
 * Accept the Likely suggestions of the image, then mark it complete once the server took them (a refused answer
 * puts the suggestion back, and the image stays as it was).
 * @param {Object} s - the state of the screen (`createState`).
 * @param {string} imageId - the image the dialog was opened on.
 * @returns {Promise<void>} resolves when the image is marked, or left as it was.
 */
async function acceptRest(s, imageId) {
  if (s.queue.current()?.id !== imageId || s.review.acceptAll() === 0) {
    return;
  }
  await s.review.settled(imageId);
  if (s.queue.current()?.id === imageId && s.review.tally().total === 0 && !currentState(s)?.complete) {
    toggleComplete(s);
  }
}

/**
 * Give the image whose last change Undo takes back: the one on screen, or else the one marked complete before it.
 * @param {Object} s - the state of the screen (`createState`).
 * @returns {string|null} the id of the image, or null when there is nothing to undo.
 */
export function undoTarget(s) {
  const image = s.queue.current();
  const fixed = s.review.brush?.().touched() ?? false;  // a brush stroke of Correct on a suggested mask
  const own = image && (s.session.canUndo(image.id) || s.review.canUndo(image.id));
  if (own || (image && (s.review.canUndoEdit() || fixed))) {
    return image.id;
  }
  if (s.markedId !== null && s.session.canUndo(s.markedId)) {
    return s.markedId;
  }
  s.markedId = null;
  return null;
}

/**
 * Ask before deleting every box of the image on screen (the "more" menu): the dialog names the count.
 * @param {Object} s - the state of the screen (`createState`).
 */
export function removeAllBoxes(s) {
  const image = s.queue.current();
  const count = s.editor.boxes().length;
  if (!image || count === 0) {
    return;
  }
  openDialog({
    title: s.say("ui.boxes.delete_all.title", { count }),
    body: s.say("ui.boxes.delete_all.body", { count }),
    actions: [{ label: s.say("ui.boxes.delete_all.confirm", { count }), kind: "danger", onClick: () => deleteEveryBox(s, image, count) }],
  });
}

/**
 * Delete every box of the image on screen; a toast offers Undo.
 * @param {Object} s - the state of the screen (`createState`).
 * @param {Object} image - the image the dialog was opened on.
 * @param {number} count - how many boxes it had.
 */
function deleteEveryBox(s, image, count) {
  if (s.queue.current()?.id !== image.id || !s.editor.deleteAll()) {
    return;
  }
  showToast(s.say("ui.boxes.delete_all.done", { count }), {
    kind: "ok",
    plain: true,
    actionLabel: t("ui.label.undo"),
    onAction: () => undoOn(s, image.id),
    timeout: UNDO_TOAST_MS,
    group: UNDO_GROUP,
  });
}

/**
 * Undo the last change of an image that may no longer be on screen (the Undo of a toast), and show it.
 * @param {Object} s - the state of the screen (`createState`).
 * @param {string} imageId - the image.
 */
function undoOn(s, imageId) {
  if (s.queue.current()?.id === imageId) {
    travel(s, true);
    return;
  }
  const state = s.session.undo(imageId);
  if (state === null) {
    return;
  }
  s.queue.setBoxes(imageId, { boxes: state.boxes.length, complete: state.complete, status: state.status });
  const index = s.queue.indexOfId(imageId);
  if (index !== -1) {
    s.queue.select(index);  // showImage draws the state kept in the session
  }
  announce(s, t("ui.label.undo.done"));
}

/**
 * Mark a class "not here" on the image on screen, or take the mark off (N for the current class).
 * @param {Object} s - the state of the screen (`createState`).
 * @param {string} classId - the class.
 */
export function toggleAbsent(s, classId) {
  const state = currentState(s);
  const item = s.byId.get(classId);
  if (!state || !item) {
    return;
  }
  if (!state.absent.includes(classId) && s.editor.boxes().some((box) => box.class_id === classId)) {
    showToast(s.say("ui.boxes.absent.has_boxes", { name: item.name }), { kind: "error" });
    return;
  }
  const absent = state.absent.includes(classId) ? state.absent.filter((id) => id !== classId) : [...state.absent, classId];
  changeMarks(s, { absent });
  announce(s, t(absent.includes(classId) ? "ui.boxes.absent.done" : "ui.boxes.absent.undone", { name: item.name }));
  if (absent.includes(classId)) {
    showHelpOnce(s);
  }
}

/**
 * Say once per project, under the image, what complete images and "not here" are for.
 * @param {Object} s - the state of the screen (`createState`).
 */
function showHelpOnce(s) {
  if (readSetting(s.helpKey) === "seen") {
    return;
  }
  writeSetting(s.helpKey, "seen");
  const note = s.q("#label-note");
  note.hidden = false;
  note.dataset.kind = HELP_NOTE;
  paintHelp(s);
}

/**
 * Undo or redo the last change of the image on screen; while a polygon is being drawn, or while click-to-segment
 * holds prompts, undo removes the last vertex or prompt and redo does nothing.
 * @param {Object} s - the state of the screen (`createState`).
 * @param {boolean} back - true to undo, false to redo.
 */
export function travel(s, back) {
  if (s.shaped && (s.editor.drawing() || s.editor.sam.busy())) {
    if (back && s.editor.drawing()) {
      s.editor.removeLastPoint();  // undo takes back the last vertex or prompt being placed, not the last saved change
    } else if (back) {
      s.editor.sam.removeLast();
    }
    return;
  }
  const image = s.queue.current();
  if (back && undoCopy(s)) {
    return;  // a copy that was not kept goes away whole, and nothing was written
  }
  if (image && (back ? s.review.undoEdit() : s.review.redoEdit())) {
    announce(s, t(back ? "ui.label.undo.done" : "ui.boxes.redo_done"));
    return;  // a change of Correct on a suggestion not answered yet walks back like a drawn box
  }
  if (back && image && s.review.brush?.().touched() && s.review.brush().undoStroke()) {
    return;  // a stroke of the brush of Correct on a suggested mask (the button does what Ctrl+Z does)
  }
  if (back && image && s.review.canUndo(image.id)) {
    s.review.undo(image.id);  // the last write was an answer to a suggested box: the server takes it back
    return;
  }
  if (back && !(image && s.session.canUndo(image.id)) && undoLastCheck(s)) {
    return;  // "Check labels": the image confirmed last is not checked any more and opens again
  }
  if (back && image && !s.session.canUndo(image.id) && s.markedId !== null) {
    const target = undoTarget(s);
    if (target !== null) {
      undoOn(s, target);  // the image marked complete before this one opened: go back to it, as in classes
      return;
    }
  }
  const before = image ? s.session.state(image.id) : null;
  const state = image ? (back ? s.session.undo(image.id) : s.session.redo(image.id)) : null;
  if (state !== null && before) {
    recount(s, before, state);
  }
  if (state === null) {
    showToast(t(back ? "ui.label.undo.nothing" : "ui.boxes.redo_nothing"));
    return;
  }
  uncheck(s, image.id);
  s.editor.setBoxes(state.boxes, s.session.seen(image.id));
  s.queue.setBoxes(image.id, { boxes: state.boxes.length, complete: state.complete, status: state.status });
  paintShapes(s);
  paintCurrent(s);
  announce(s, t(back ? "ui.label.undo.done" : "ui.boxes.redo_done"));
}

/**
 * Move the counters at once when a change makes an image labeled or unlabeled or adds or removes the last box of a
 * class: the header, the tabs (To label and Labeled) and the classes. An image whose suggested boxes still wait for
 * an answer stays in review, so a box drawn there never makes it labeled (the rule of the server). The
 * summary read after the save confirms them, so the numbers never trail the last action.
 * @param {Object} s - the state of the screen (`createState`).
 * @param {Object} before - the state of the image before the change.
 * @param {Object} after - its state after the change.
 */
export function recount(s, before, after) {
  const waiting = s.review.tally().total > 0;
  const delta = waiting ? 0 : Number(isLabeled(after)) - Number(isLabeled(before));
  const was = new Set(before.boxes.map((box) => box.class_id));
  const now = new Set(after.boxes.map((box) => box.class_id));
  const perClass = { ...s.summary.per_class };
  let classChanged = false;
  for (const id of new Set([...was, ...now])) {
    if (was.has(id) !== now.has(id)) {
      perClass[id] = Math.max(0, (perClass[id] ?? 0) + (now.has(id) ? 1 : -1));
      classChanged = true;
    }
  }
  if (delta !== 0 || classChanged) {
    s.summary = { ...s.summary, labeled: s.summary.labeled + delta, unlabeled: s.summary.unlabeled - delta, per_class: perClass };
    s.progress.update(s.summary);
    s.picker.setCounts(s.summary.per_class);
  }
  if (delta !== 0 && s.counts) {
    s.counts = { ...s.counts, to_label: Math.max(0, s.counts.to_label - delta), labeled: Math.max(0, s.counts.labeled + delta) };
    s.reviewFilter.setCounts(s.counts, s.loadedModel);
  }
}

/**
 * Keep a change of the editor: history, save, Shapes tab and the strip.
 * @param {Object} s - the state of the screen (`createState`).
 * @param {Object[]} boxes - the boxes now.
 * @param {string} kind - what changed (`add`, `move`, `resize`, `delete`, `class`).
 * @param {boolean} [keyed=false] - true for a press of the arrow keys: a run of them on the same objects is one
 *   undo step.
 */
export function changed(s, boxes, kind, keyed = false) {
  s.shapes.setAllHidden(false);  // a new or changed box is never drawn out of sight
  const image = s.queue.current();
  const state = image ? s.session.state(image.id) : null;
  if (!state) {
    return;
  }
  s.review.forgetUndo(image.id);  // the last write is now a change of the person, not an answer
  keepCopy(s);  // editing a box that was copied (or any other) confirms the whole copy
  // a class gets a box: it is no longer "not here"
  const absent = state.absent.filter((classId) => !boxes.some((box) => box.class_id === classId));
  // the last shape of a Complete image is gone: the person redraws, so the image is not read as No object
  const emptied = state.complete && state.boxes.length > 0 && boxes.length === 0;
  const next = { ...state, boxes, absent, complete: state.complete && !emptied };
  recount(s, state, next);
  uncheck(s, image.id);
  s.session.change(image.id, next, keyed ? `${kind}:${s.editor.selectedIds().join(",")}` : null);
  s.queue.setBoxes(image.id, { boxes: boxes.length, complete: next.complete, status: state.status });
  noteSource(s, image, boxes.length);
  leftMeasure(s, image.id, boxes.length);
  if (kind === "add") {
    writeSetting(s.hintKey, "seen");
  }
  paintShapes(s);
  paintCurrent(s);
  announce(s, doneText(s, boxes, kind, image));
  if (emptied) {
    tellNotComplete(s, image.id);
  }
}

/**
 * Say that an image lost its Complete mark with its last shape; the toast can mark it No object.
 * @param {Object} s - the state of the screen (`createState`).
 * @param {string} imageId - the image.
 */
function tellNotComplete(s, imageId) {
  showToast(t("ui.boxes.not_complete"), {
    plain: true,
    actionLabel: t("ui.status.no_object"),
    onAction: () => s.queue.current()?.id === imageId && changeMarks(s, { complete: true }),
    timeout: UNDO_TOAST_MS,
    group: UNDO_GROUP,
  });
}

/**
 * Write what a change did; a move or a resize also says where the shape is now and its size.
 * @param {Object} s - the state of the screen (`createState`).
 * @param {Object[]} boxes - the boxes (or shapes) after the change.
 * @param {string} kind - what changed (`add`, `move`, `resize`, `delete`, `class`).
 * @param {{width: number, height: number}} image - the image, with its size in pixels.
 * @returns {string} for example "Box moved to 258, 202. Size 128 by 96 pixels."
 */
export function doneText(s, boxes, kind, image) {
  const id = s.editor.selected()?.id;
  const shape = kind === "move" || kind === "resize" ? boxes.find((box) => box.id === id) : null;
  return shape?.bbox ? s.say(`ui.boxes.done.${kind}_at`, framePixels(image, shape)) : s.say(`ui.boxes.done.${kind}`);
}

/**
 * Correct the queue and the counts after a write the server accepted.
 * @param {Object} s - the state of the screen (`createState`).
 * @param {string} imageId - the image.
 * @param {Object} state - what the server keeps.
 */
export function saved(s, imageId, state) {
  if (uncheck(s, imageId) && s.queue.current()?.id === imageId) {
    paintCurrent(s);  // a change that did not pass the editor (an answer, an undo from a toast)
  }
  s.queue.setBoxes(imageId, { boxes: state.boxes.length, complete: state.complete, status: state.status });
  leftMeasure(s, imageId, state.boxes.length);
  if (s.queue.current()?.id === imageId) {
    noteSource(s, s.queue.current(), state.boxes.length);  // an accepted suggestion gives boxes too
    readIssues(s, imageId);  // the geometry checks read the label as saved
  }
  countLater(s);
  summaryLater(s);
}

/**
 * Read the counts (classes, progress, review) again a moment from now, after the last change.
 * @param {Object} s - the state of the screen (`createState`).
 */
function summaryLater(s) {
  window.clearTimeout(s.summaryTimer);
  s.summaryTimer = window.setTimeout(() => refreshSummary(s), SUMMARY_DELAY_MS);
}

/**
 * Take the check off an image whose label changed, at once (the server drops it with the next write, because the
 * label gets a new revision): the Checked row of the Info tab goes, as on the screen of classes.
 * @param {Object} s - the state of the screen (`createState`).
 * @param {string} imageId - the image.
 * @returns {boolean} true when the image was checked.
 */
export function uncheck(s, imageId) {
  const image = s.queue.itemAt(s.queue.indexOfId(imageId));
  if (!image?.checked_at) {
    return false;
  }
  image.checked_at = null;
  return true;
}

/**
 * Remember that boxes a person made took an image kept to measure out of the measure (the band goes away).
 * @param {Object} s - the state of the screen (`createState`).
 * @param {string} imageId - the image.
 * @param {number} boxes - how many boxes it has now.
 */
export function leftMeasure(s, imageId, boxes) {
  const image = s.queue.current();
  if (boxes > 0 && image?.id === imageId && image.reference && !image.reference.seen) {
    s.queue.update(imageId, { reference: { ...image.reference, seen: true } });
  }
}

/**
 * Take an answer (or an undo) of a suggested box that the server saved: show the label it made.
 * @param {Object} s - the state of the screen (`createState`).
 * @param {string} imageId - the image.
 * @param {Object} state - what the server keeps now.
 */
export function reviewSaved(s, imageId, state) {
  saved(s, imageId, state);
  if (s.queue.current()?.id === imageId) {
    s.editor.setBoxes(state.boxes, s.session.seen(imageId));
    paintShapes(s);
    paintCurrent(s);
  }
}

/** The words of each kind of change a tab made to the boxes of an image. */
const CHANGE_KEYS = { added: "ui.boxes.conflict.added", removed: "ui.boxes.conflict.removed", changed: "ui.boxes.conflict.changed" };

/**
 * Say in words what one tab changed: the boxes added, removed and changed (with their classes) and the marks.
 * @param {Object} s - the state of the screen (`createState`).
 * @param {Object} before - the state both tabs started from.
 * @param {Object} after - the state of that tab.
 * @returns {string} for example "removed 1 box of person".
 */
function changeText(s, before, after) {
  const change = changesOf(before, after);
  const parts = Object.entries(CHANGE_KEYS).filter(([kind]) => change[kind].length > 0).map(([kind, key]) => {
    const names = [...new Set(change[kind].map((box) => s.byId.get(box.class_id)?.name ?? "?"))];
    return s.say(key, { count: change[kind].length, classes: names.join(", ") });
  });
  if (change.marks) {
    parts.push(s.say("ui.boxes.conflict.marks"));
  }
  return parts.length > 0 ? parts.join(", ") : s.say("ui.boxes.conflict.nothing");
}

/**
 * Ask what to keep when another tab changed the boxes of an image first: what each tab changed since this one last
 * saved, and the choice to keep both (the change of this tab on top of the other's), one or the other.
 * @param {Object} s - the state of the screen (`createState`).
 * @param {string} imageId - the image.
 * @param {Object} theirs - the state the server has.
 * @param {Object} mine - the state of this tab.
 * @param {Object} base - the state this tab saved last.
 */
export function askConflict(s, imageId, theirs, mine, base) {
  const choice = { mineKept: false };
  openConflict({
    title: s.say("ui.boxes.conflict.title"),
    text: s.say("ui.boxes.conflict.body", { theirs: changeText(s, base, theirs), mine: changeText(s, base, mine) }),
    keepTheirs: s.say("ui.boxes.conflict.keep_theirs"),
    keepMine: s.say("ui.boxes.conflict.keep_mine"),
    onKeepMine: () => keepMine(s, choice, imageId, theirs, mine),
    keepBoth: { label: s.say("ui.boxes.conflict.keep_both"), onClick: () => keepBoth(s, choice, imageId, theirs, mine, base) },
    // any other way out (the first button, Close, Esc) keeps what the other tab saved, as the hint says
    onClose: () => closeConflict(s, choice, imageId, theirs),
  });
}

/**
 * Read the image on screen again when the tab comes back, and draw what another tab saved on it meanwhile (nothing
 * happens while this tab has a change on its way, a copy waiting or a dialog open: the save tells a conflict then).
 * @param {Object} s - the state of the screen (`createState`).
 * @returns {Promise<void>} resolves when the image is drawn again, or left as it was.
 */
export async function readCurrentAgain(s) {
  const id = s.queue.current()?.id;
  const state = id ? s.session.state(id) : null;
  const quiet = () => !s.session.pending() && !s.session.isStaged(id) && !document.querySelector("dialog[open]");
  if (!state || !quiet()) {
    return;
  }
  const out = await s.session.latest(id);
  if (out && out.rev !== state.rev && s.queue.current()?.id === id && s.session.state(id) === state && quiet()) {
    await s.review.refresh(id);
  }
}

/**
 * Draw the image again from the session after a conflict was settled, when it is still the one on screen, and read
 * the counts again (the other tab changed them, and what this tab kept changes them once more).
 * @param {Object} s - the state of the screen (`createState`).
 * @param {string} imageId - the image.
 */
export function showKept(s, imageId) {
  summaryLater(s);
  if (s.queue.current()?.id === imageId) {
    s.editor.setBoxes(s.session.state(imageId).boxes, s.session.seen(imageId));
    paintShapes(s);
    paintCurrent(s);
  }
}

/**
 * Keep the boxes of this tab after a conflict.
 * @param {Object} s - the state of the screen (`createState`).
 * @param {{mineKept: boolean}} choice - what the dialog settled so far.
 * @param {string} imageId - the image.
 * @param {Object} theirs - the state the server has.
 * @param {Object} mine - the state of this tab.
 */
function keepMine(s, choice, imageId, theirs, mine) {
  choice.mineKept = true;
  s.session.keepMine(imageId, theirs, mine);
  showKept(s, imageId);
}

/**
 * Keep both changes after a conflict (the history of the image takes the other tab's change too).
 * @param {Object} s - the state of the screen (`createState`).
 * @param {{mineKept: boolean}} choice - what the dialog settled so far.
 * @param {string} imageId - the image.
 * @param {Object} theirs - the state the server has.
 * @param {Object} mine - the state of this tab.
 * @param {Object} base - the state this tab saved last.
 */
function keepBoth(s, choice, imageId, theirs, mine, base) {
  choice.mineKept = true;
  s.session.keepBoth(imageId, theirs, mine, base);
  showKept(s, imageId);
}

/**
 * Keep what the other tab saved when the dialog closes any other way (the first button, Close, Esc).
 * @param {Object} s - the state of the screen (`createState`).
 * @param {{mineKept: boolean}} choice - what the dialog settled so far.
 * @param {string} imageId - the image.
 * @param {Object} theirs - the state the server has.
 */
function closeConflict(s, choice, imageId, theirs) {
  if (!choice.mineKept) {
    s.session.keepTheirs(imageId, theirs);
    showKept(s, imageId);
  }
}
