/**
 * "Check labels" on every Label screen (classes and anomaly, boxes, polygons and masks): a second look over the
 * labeled images whose label is not checked yet (all of them, one class, or the flagged ones). The bar above the
 * work area says which images it walks and how far it got ("12 of 80 checked"). C (or Confirm) marks the label
 * checked and opens the next image; on classes a class (a digit, Shift + digit or the picker) changes the label and
 * checks it, on boxes and masks the shapes are fixed in the editor first and C checks what is there; Shift + M (or
 * Flag) flags the image, which checks it too (a flag is an answer: someone must decide this image), and the next
 * image opens. A checked image leaves the walk; Ctrl + Z (in its turn among the other changes) or the Undo of its
 * message brings it back and opens it, and takes the flag off when the flag checked it. Removing a flag later keeps
 * the image checked. Checks and flags never change what a model learns or how it is measured.
 *
 * The screen gives what differs (`buildCheck(s, screen)`): how it shows an image and its empty state, how it goes
 * back to a review segment, how it reads its counts again, whether an image is labeled, the name a check is said
 * with, and the help and the hint of the bar.
 * @module components/label/label-check
 */

import { ApiError, api, errorText } from "../../shell/api.js";
import { el } from "../../shell/dom.js";
import { formatNumber } from "../../shell/format.js";
import { t } from "../../shell/i18n.js";
import { icon } from "../../shell/icons.js";
import { CHECKING, keepClassesInRoute } from "../../shell/image-filter.js";
import { showToast } from "../../shell/toast.js";
import { UNDO_TOAST_MS } from "./label-config.js";
import { readMarks, sendFlag } from "../image-flags.js";
import { onLabelFlag, toggleFlag } from "./label-flags.js";
import { createPopover } from "../popover.js";
import { scopeQuery } from "../scope-bar.js";

/** The choice of the images to walk: every labeled image. */
const ALL_LABELED = "all";

/** The choice of the images to walk: the flagged ones. */
const FLAGGED = "flagged";

/** The choice of the images to walk: the classes chosen in the filter of the queue (more than one). */
const FILTER_CLASSES = "classes";

/** The start of the value of the choice of one class (`class:c001`). */
const CLASS_PREFIX = "class:";

/**
 * Tell whether the screen walks the labels to check.
 * @param {Object} s - the state of the screen (`filter`).
 * @returns {boolean} true in "Check labels".
 */
export function isChecking(s) {
  return s.filter?.kind === CHECKING;
}

/**
 * Give the filter of the queue for a choice of the images to walk.
 * @param {string} which - `all`, `flagged`, `classes` or `class:<id>`.
 * @param {string[]} classIds - the classes of the filter now (kept for `classes`).
 * @returns {{kind: string, classIds: string[], flagged: boolean}} the filter.
 */
export function checkFilter(which, classIds) {
  if (which === FLAGGED) {
    return { kind: CHECKING, classIds: [], flagged: true };
  }
  if (which.startsWith(CLASS_PREFIX)) {
    return { kind: CHECKING, classIds: [which.slice(CLASS_PREFIX.length)], flagged: false };
  }
  return { kind: CHECKING, classIds: which === FILTER_CLASSES ? classIds : [], flagged: false };
}

/**
 * Give the choice that shows a filter of "Check labels" in the select.
 * @param {{classIds?: string[], flagged?: boolean}} filter - the filter.
 * @returns {string} `flagged`, `all`, `class:<id>` or `classes`.
 */
function whichOf(filter) {
  const ids = filter.classIds ?? [];
  if (filter.flagged) {
    return FLAGGED;
  }
  if (ids.length === 0) {
    return ALL_LABELED;
  }
  return ids.length === 1 ? `${CLASS_PREFIX}${ids[0]}` : FILTER_CLASSES;
}

/**
 * Open the image at a place of the queue after one left it: that place, else the one before, else nothing (the
 * empty state of the list).
 * @param {Object} s - the state of the screen (`queue`).
 * @param {number} index - the place.
 * @param {Function} showImage - draws an image of the screen, `(s, index, image)`; `(s, -1, null)` shows none.
 * @returns {Promise<void>} resolves when the image (or the empty state) is shown.
 */
export async function openNear(s, index, showImage) {
  if (!s.queue.itemAt(index)) {
    await s.queue.loadMore();
  }
  if (s.queue.itemAt(index)) {
    s.queue.select(index);
  } else if (s.queue.itemAt(index - 1)) {
    s.queue.select(index - 1);
  } else {
    showImage(s, -1, null);
  }
}

/**
 * @typedef {Object} CheckScreen
 * @property {Function} showImage - `(s, index, image)`, draws an image of the screen (`(s, -1, null)`: none).
 * @property {Function} showEmpty - `(s, text, action)`, the empty state in place of the image with one button.
 * @property {Function} chooseReview - `(s, next)`, goes to a segment of the review filter.
 * @property {Function} refreshSummary - `(s)`, reads the counts of the screen again.
 * @property {Function} labeled - `(s, image)`, true while the image has a label to check.
 * @property {Function} [settle] - `(s, image)`, resolves once the label on screen is saved (checked as it is).
 * @property {Function} name - `(s, image)`, what "Checked: …" names (the class, or the image).
 * @property {Function} [keep] - `(s, check)`, keeps a confirm on the undo history of the screen (else Ctrl + Z of the
 *   screen asks `undoLastCheck` first).
 * @property {Function} [take] - `(s, check)`, takes a confirm off that history; true when it was still there.
 * @property {Function} help - `(s)`, the title of the "Check labels" button.
 * @property {Function} hint - `(s)`, the sentence on the keys, behind the "?" at the end of the bar.
 */

/**
 * Build the "Check labels" button (beside the segments of the review filter) and the bar of the walk.
 * @param {Object} s - the state of the screen (`reviewFilter`, `queue`, `filters`, `canvas` and the classes are built).
 * @param {CheckScreen} screen - what the screen does for the walk.
 */
export function buildCheck(s, screen) {
  const c = { done: 0, counts: null, saving: new Set(), ended: false, screen, left: new Map(), confirms: [], walk: 0 };
  c.openText = el("span");
  c.button = el("button", { type: "button", class: "btn btn-secondary btn-sm label-check-open", "aria-pressed": "false", onclick: () => toggleCheck(s) }, icon("check"), c.openText);
  c.title = el("h2", { class: "label-check-title", id: "label-check-title" });
  c.whichLabel = el("label", { class: "label-check-which-label", for: "label-check-which" });
  c.which = el("select", { class: "input input-sm label-check-which", id: "label-check-which", onchange: () => enterCheck(s, c.which.value) });
  c.progressText = el("p", { class: "label-check-progress num", role: "status" });
  c.fill = el("span", { class: "label-check-fill" });
  c.confirmText = el("span");
  c.confirm = el("button", { type: "button", class: "btn btn-primary btn-sm label-check-confirm", onclick: () => confirmCheck(s) }, icon("check"), c.confirmText);
  c.flagText = el("span");
  c.flag = el("button", { type: "button", class: "btn btn-secondary btn-sm label-check-flag", "aria-pressed": "false", onclick: () => toggleFlag(s) }, icon("flag"), c.flagText);
  c.stopText = el("span");
  c.stop = el("button", { type: "button", class: "btn btn-ghost btn-sm label-check-stop", onclick: () => leaveCheck(s) }, icon("close"), c.stopText);
  // the sentence on the keys sits behind a "?" at the end of the bar, so the bar keeps one row above the image
  c.help = el("button", { type: "button", class: "btn btn-ghost btn-icon btn-sm label-check-help", "aria-controls": "label-check-hint" }, icon("help"));
  c.hint = el("p", { class: "muted popover-panel label-check-hint", id: "label-check-hint", hidden: true });
  c.element = el(
    "section",
    { class: "label-check", "aria-labelledby": "label-check-title", hidden: true },
    c.title,
    el("div", { class: "label-check-pick" }, c.whichLabel, c.which),
    el("div", { class: "label-check-count" }, c.progressText, el("span", { class: "label-check-bar", "aria-hidden": "true" }, c.fill)),
    el("div", { class: "label-check-actions" }, c.confirm, c.flag, c.stop, el("span", { class: "label-check-more" }, c.help, c.hint)),
  );
  createPopover({ wrapper: c.help.parentElement, button: c.help, panel: c.hint });
  s.check = c;
  s.onFlagged = (change) => afterFlag(s, change);
  s.flagChecks = (image) => isChecking(s) && c.screen.labeled(s, image);  // a flag here checks the image
  s.reviewFilter.element.querySelector(".review-row-upper")?.append(c.button);
  s.root.querySelector("#label-layout").before(c.element);
  paintWhich(s);
  paintCheck(s);
  readCheckCounts(s);
}

/**
 * Read again how many labels of the task or job on screen wait for a check (the count on the "Check labels" button).
 * @param {Object} s - the state of the screen.
 * @returns {Promise<void>} resolves when the count is drawn (a failed read keeps the button without it).
 */
export async function readCheckCounts(s) {
  try {
    s.check.counts = await readMarks(s.project.id, s.project.type, [], s.scope ? scopeQuery(s.scope) : {});
  } catch (error) {
    if (!(error instanceof ApiError)) {
      throw error;
    }
  }
  if (s.signal.aborted) {
    return;
  }
  if (isChecking(s) && s.check.ended) {
    showCheckEnd(s);  // the end of the walk names the labels still waiting elsewhere with the new count
  } else {
    paintCheck(s);
  }
}

/**
 * Write the choices of the images to walk: every labeled image, the flagged ones, the classes of the filter (only
 * while more than one is chosen there) and one class each.
 * @param {Object} s - the state of the screen.
 */
export function paintWhich(s) {
  const c = s.check;
  const several = isChecking(s) && (s.filter.classIds ?? []).length > 1 && !s.filter.flagged;
  c.which.replaceChildren(
    el("option", { value: ALL_LABELED, text: t("ui.check.which_all") }),
    el("option", { value: FLAGGED, text: t("ui.check.which_flagged") }),
    ...(several ? [el("option", { value: FILTER_CLASSES, text: t("ui.check.which_classes") })] : []),
    ...s.classes.map((item) => el("option", { value: `${CLASS_PREFIX}${item.id}`, text: t("ui.check.which_class", { name: item.name }) })),
  );
  c.which.value = isChecking(s) ? whichOf(s.filter) : ALL_LABELED;
}

/**
 * Draw the button and the bar from the filter on screen: the texts, the progress and which buttons work.
 * @param {Object} s - the state of the screen (`check`, `filter` and `queue`).
 */
export function paintCheck(s) {
  const c = s.check;
  if (!c) {
    return;
  }
  const on = isChecking(s);
  const waiting = c.counts?.not_checked ?? 0;
  c.openText.textContent = waiting > 0 ? t("ui.check.open_count", { number: formatNumber(waiting) }) : t("ui.check.open");
  c.button.title = waiting > 0 ? `${c.screen.help(s)} ${t("ui.check.open_count_help", { number: formatNumber(waiting) })}` : c.screen.help(s);
  c.button.setAttribute("aria-pressed", String(on));
  // nothing waits for a check and nothing is flagged: the walk would be empty
  c.button.hidden = !on && c.counts !== null && waiting === 0 && c.counts.flagged === 0;
  c.element.hidden = !on;
  if (!on) {
    return;
  }
  c.title.textContent = t("ui.check.title");
  c.whichLabel.textContent = t("ui.check.which");
  c.confirmText.textContent = t("ui.check.confirm");
  c.confirm.title = t("ui.check.confirm_key");
  c.flagText.textContent = t("ui.flags.flag");
  c.flag.title = t("ui.check.flag_key");
  c.stopText.textContent = t("ui.check.leave");
  c.stop.title = t("ui.check.leave");
  c.stop.setAttribute("aria-label", t("ui.check.leave"));
  c.hint.textContent = c.screen.hint(s);
  c.help.title = c.hint.textContent;
  c.help.setAttribute("aria-label", t("ui.check.help"));
  const { total } = s.queue.state();
  const all = c.done + total;
  c.progressText.parentElement.hidden = all === 0;  // nothing to walk: the empty state says so
  c.progressText.textContent = t("ui.check.progress", { done: formatNumber(c.done), total: formatNumber(all) });
  c.fill.style.width = `${all === 0 ? 0 : Math.round((c.done * 100) / all)}%`;
  const image = s.queue.current();
  c.ended = c.ended && !image;
  c.confirm.disabled = !image || !c.screen.labeled(s, image);
  c.flag.disabled = !image;
  c.flag.setAttribute("aria-pressed", String(Boolean(image?.flag)));
}

/**
 * Start or leave "Check labels" (the button beside the segments).
 * @param {Object} s - the state of the screen.
 */
function toggleCheck(s) {
  if (isChecking(s)) {
    leaveCheck(s);
  } else {
    enterCheck(s, ALL_LABELED);
  }
}

/**
 * Start the counter of the walk again at 0: the images walked are not the same any more (another choice, or other
 * classes in the filter of the queue). A check of the walk before is no longer counted, nor brought back here.
 * @param {Object} s - the state of the screen (`check`).
 */
function restartWalk(s) {
  s.check.done = 0;
  s.check.ended = false;
  s.check.walk += 1;
  s.check.confirms = [];
  s.check.left.clear();
}

/**
 * The filter of the queue changed while walking (a class added or taken off in the image list): the walk goes on
 * over the images of the new filter, counted from 0, so "x of y checked" is of those images only.
 * @param {Object} s - the state of the screen.
 */
export function checkScopeChanged(s) {
  restartWalk(s);
  paintWhich(s);
  paintCheck(s);
}

/**
 * Walk the labels to check of a choice from the start: the counter of this walk starts at 0.
 * @param {Object} s - the state of the screen.
 * @param {string} which - `all`, `flagged`, `classes` or `class:<id>`.
 */
export function enterCheck(s, which) {
  restartWalk(s);
  s.filter = checkFilter(which, s.filter.classIds ?? []);
  s.classIds = s.filter.classIds;
  keepClassesInRoute(s.filter, s.classes);
  s.reviewFilter.set({ segment: null, level: null });
  s.filters.set(s.filter);
  paintWhich(s);
  paintCheck(s);
  s.queue.reload(s.filter);
  s.check.screen.refreshSummary(s);  // the counts of the segments are of the classes chosen
}

/**
 * Leave "Check labels" for the labeled images (the classes chosen stay), at the image on screen.
 * @param {Object} s - the state of the screen.
 */
export function leaveCheck(s) {
  const image = s.queue.current();
  const keep = image ? { id: image.id, index: Math.max(0, s.queue.index()) } : null;
  s.check.screen.chooseReview(s, { segment: "labeled", level: null }, keep);
  paintCheck(s);
  s.canvas.element.focus({ preventScroll: true });
}

/**
 * Confirm the label of the image on screen (C, Confirm): it is checked, leaves the walk and the next image opens.
 * A change still on its way to the server is saved first, so the check is of the label on screen.
 * @param {Object} s - the state of the screen.
 * @returns {Promise<void>} resolves when the API has answered.
 */
export async function confirmCheck(s) {
  const image = s.queue.current();
  if (!isChecking(s) || !image || !s.check.screen.labeled(s, image)) {
    return;
  }
  await s.check.screen.settle?.(s, image);
  if (s.check.screen.labeled(s, image)) {
    await markChecked(s, image, true);
  }
}

/**
 * Check the new label of an image whose class was changed in "Check labels" (called once the label is saved).
 * @param {Object} s - the state of the screen.
 * @param {Object} image - the image of the queue.
 * @returns {Promise<void>} resolves when the API has answered.
 */
export async function checkChanged(s, image) {
  if (isChecking(s) && s.check.screen.labeled(s, image) && s.queue.indexOfId(image.id) !== -1) {
    await markChecked(s, image, false);
  }
}

/**
 * Mark the label of an image checked, then take it out of the walk and open the next one. The write comes first, so
 * the next page of the walk never brings the image back; a second press on the same image waits for the first.
 * @param {Object} s - the state of the screen.
 * @param {Object} image - the image of the queue.
 * @param {boolean} say - show "Checked" with Undo (a class change has its own message).
 * @param {boolean} [flagged=false] - the flag checked it: the message says so, and an undo takes the flag off too.
 * @returns {Promise<void>} resolves when the image left the walk (or the API refused).
 */
async function markChecked(s, image, say, flagged = false) {
  if (s.check.saving.has(image.id)) {
    return;
  }
  s.check.saving.add(image.id);
  try {
    await api(`${s.base}/checked/add`, { method: "POST", body: { ids: [image.id] }, quiet: true });
  } catch (error) {
    if (!(error instanceof ApiError)) {
      throw error;
    }
    showToast(`${t("ui.check.not_saved")} ${errorText(error)}`, { kind: "error" });
    return;
  } finally {
    s.check.saving.delete(image.id);
  }
  image.checked_at = new Date().toISOString();
  const removed = isChecking(s) ? s.queue.remove(image.id) : null;
  if (removed) {
    s.check.done += 1;
    s.check.left.set(image.id, { image, index: removed.index, walk: s.check.walk });  // an undo of its class change brings it back
  }
  if (removed?.wasCurrent) {
    await openNear(s, removed.index, s.check.screen.showImage);
  }
  paintCheck(s);
  readCheckCounts(s);
  if (say) {
    const check = { image, index: removed?.index ?? 0, walk: s.check.walk, flagged };
    keepConfirm(s, check);
    const text = flagged ? "ui.check.flagged" : "ui.check.checked";
    showToast(t(text, { name: s.check.screen.name(s, image) }), { kind: "ok", plain: true, group: "check-answer", actionLabel: t("ui.label.undo"), onAction: () => undoFromToast(s, check), timeout: UNDO_TOAST_MS });
  }
}

/**
 * Keep a confirm so Ctrl + Z takes it back in its turn: on the undo history of the screen when it has one, else on
 * the list of the confirms of the walk.
 * @param {Object} s - the state of the screen.
 * @param {{image: Object, index: number, walk: number}} check - the image checked, its place and its walk.
 */
function keepConfirm(s, check) {
  if (s.check.screen.keep) {
    s.check.screen.keep(s, check);
  } else {
    s.check.confirms.push(check);
  }
}

/**
 * The Undo of the "Checked" message: take the check back unless Ctrl + Z already did.
 * @param {Object} s - the state of the screen.
 * @param {{image: Object, index: number, walk: number}} check - the confirm.
 * @returns {Promise<void>} resolves when the API has answered.
 */
async function undoFromToast(s, check) {
  const at = s.check.confirms.indexOf(check);
  if (at >= 0) {
    s.check.confirms.splice(at, 1);
  }
  if (at >= 0 || s.check.screen.take?.(s, check)) {
    await undoConfirm(s, check);
  }
}

/**
 * Take back the last confirm of the walk when the screen keeps no undo history of its own (Ctrl + Z).
 * @param {Object} s - the state of the screen.
 * @returns {boolean} true when there was one to take back.
 */
export function undoLastCheck(s) {
  const check = s.check?.confirms.pop();
  if (check) {
    undoConfirm(s, check);
  }
  return Boolean(check);
}

/**
 * Take back a confirm: the label is not checked any more, the image is back in the walk and opens, and the message
 * names it.
 * @param {Object} s - the state of the screen.
 * @param {{image: Object, index: number, walk: number}} check - the confirm.
 * @returns {Promise<void>} resolves when the API has answered.
 */
export async function undoConfirm(s, check) {
  if (!(await undoCheck(s, check))) {
    return;
  }
  if (check.flagged && check.image.flag) {
    // one step: the flag that checked the image goes with the check
    const change = { kind: "remove", ids: [check.image.id] };
    await sendFlag(s.project.id, change, null, (done) => onLabelFlag(s, s.flag, done));
  }
  const text = check.flagged ? "ui.check.flag_undone" : "ui.check.undone";
  showToast(t(text, { name: s.check.screen.name(s, check.image) }), { kind: "ok", plain: true, group: "check-answer" });
}

/**
 * Bring back to the walk an image whose class change (checked with it) was undone: the server no longer counts it
 * checked, as its label changed again.
 * @param {Object} s - the state of the screen.
 * @param {string} imageId - the image.
 */
export function bringBack(s, imageId) {
  const left = s.check?.left.get(imageId);
  if (!left || !isChecking(s) || s.queue.indexOfId(imageId) !== -1) {
    return;
  }
  s.check.left.delete(imageId);
  left.image.checked_at = null;
  putBack(s, left);
  readCheckCounts(s);
}

/**
 * Put an image back in the walk at its place and open it (a check undone). A check of an earlier walk only counts
 * again: the image may not belong to the walk on screen.
 * @param {Object} s - the state of the screen.
 * @param {{image: Object, index: number, walk: number}} check - the image, its place in the queue and its walk.
 */
function putBack(s, { image, index, walk }) {
  if (walk !== s.check.walk) {
    return;
  }
  s.check.done = Math.max(0, s.check.done - 1);
  s.check.ended = false;
  if (isChecking(s) && s.queue.indexOfId(image.id) === -1) {
    s.queue.select(s.queue.restore(image, index));
  }
  paintCheck(s);
}

/**
 * Undo a check: the label is not checked any more and the image is back in the walk.
 * @param {Object} s - the state of the screen.
 * @param {{image: Object, index: number, walk: number}} check - the image, its place in the queue and its walk.
 * @returns {Promise<boolean>} true once undone, false when the API refused (a message says why).
 */
async function undoCheck(s, check) {
  const { image } = check;
  try {
    await api(`${s.base}/checked/remove`, { method: "POST", body: { ids: [image.id] }, quiet: true });
  } catch (error) {
    if (!(error instanceof ApiError)) {
      throw error;
    }
    showToast(`${t("ui.check.not_saved")} ${errorText(error)}`, { kind: "error" });
    return false;
  }
  image.checked_at = null;
  s.check.left.delete(image.id);
  putBack(s, check);
  readCheckCounts(s);
  return true;
}

/**
 * A flag was saved on the screen: in "Check labels" flagging the image on screen is an answer, so its label is
 * checked, it leaves the walk and the next image opens; the focus goes back to the image.
 * @param {Object} s - the state of the screen.
 * @param {{kind: string, ids: string[]}} change - what changed.
 * @returns {Promise<void>} resolves when the check is saved.
 */
async function afterFlag(s, change) {
  const image = s.queue.current();
  if (!isChecking(s) || change.kind !== "add" || !image || !change.ids.includes(image.id)) {
    readCheckCounts(s);
    return;
  }
  if (s.check.screen.labeled(s, image)) {
    await markChecked(s, image, true, true);
  } else {
    readCheckCounts(s);
    s.queue.move(1);
  }
  s.canvas.element.focus({ preventScroll: true });  // C and the class keys work again at once
}

/**
 * Say that nothing (or nothing more) waits for a check here, with the one button that helps: check every label when
 * other labels still wait, else leave "Check labels".
 * @param {Object} s - the state of the screen.
 */
export function showCheckEnd(s) {
  const c = s.check;
  c.ended = true;
  const text = c.done > 0 ? t("ui.check.end", { count: c.done, number: formatNumber(c.done) }) : t("ui.check.empty");
  const others = whichOf(s.filter) !== ALL_LABELED ? (c.counts?.not_checked ?? 0) : 0;
  // Stop checking stays on the bar only: the empty state offers the other labels, or no button
  const action = others > 0
    ? { label: t("ui.check.check_all", { number: formatNumber(others) }), onClick: () => enterCheck(s, ALL_LABELED) }
    : null;
  c.screen.showEmpty(s, text, action);
  paintCheck(s);
}
