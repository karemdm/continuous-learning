/**
 * "Check labels" on the Label screen of classes: a second look over the labeled images whose label is not checked
 * yet (all of them, one class, or the flagged ones). The bar above the work area says which images it walks and how
 * far it got ("12 of 80 checked"). C (or Confirm) marks the label checked and opens the next image; a class (a
 * digit, Shift + digit or the picker) changes the label and checks it; Shift + M (or Flag) opens the flag with its
 * note, and once flagged the next image opens. A checked image leaves the walk, with Undo on a toast. Checks and flags never change what a model
 * learns or how it is measured.
 * @module components/label/label-check
 */

import { ApiError, api, errorText } from "../../shell/api.js";
import { el } from "../../shell/dom.js";
import { formatNumber } from "../../shell/format.js";
import { t } from "../../shell/i18n.js";
import { icon } from "../../shell/icons.js";
import { CHECKING, keepClassesInRoute } from "../../shell/image-filter.js";
import { showToast } from "../../shell/toast.js";
import { readMarks } from "../image-flags.js";
import { openFlag } from "../label-flags.js";
import { openAt } from "./label-nav.js";
import { showEmptyState } from "./label-paint.js";
import { chooseReview, refreshSummary } from "./label-review.js";
import { q } from "./label-state.js";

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
export function whichOf(filter) {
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
 * Build the "Check labels" button (beside the segments of the review filter) and the bar of the walk.
 * @param {Object} s - the state of the screen (`reviewFilter`, `queue` and the classes are built).
 */
export function buildCheck(s) {
  const c = { done: 0, counts: null, saving: new Set() };
  c.openText = el("span");
  c.button = el("button", { type: "button", class: "btn btn-secondary btn-sm label-check-open", "aria-pressed": "false", onclick: () => toggleCheck(s) }, icon("check"), c.openText);
  c.title = el("h2", { class: "label-check-title", id: "label-check-title" });
  c.whichLabel = el("label", { class: "label-check-which-label", for: "label-check-which" });
  c.which = el("select", { class: "input input-sm label-check-which", id: "label-check-which", onchange: () => enterCheck(s, c.which.value) });
  c.progressText = el("p", { class: "label-check-progress num", role: "status" });
  c.fill = el("span", { class: "label-check-fill" });
  c.confirmText = el("span");
  c.confirm = el("button", { type: "button", class: "btn btn-primary label-check-confirm", onclick: () => confirmCheck(s) }, icon("check"), c.confirmText, el("kbd", { class: "label-check-key", text: "C" }));
  c.flagText = el("span");
  c.flag = el("button", { type: "button", class: "btn btn-secondary label-check-flag", onclick: () => openFlag(s) }, icon("flag"), c.flagText, el("kbd", { class: "label-check-key", text: "Shift + M" }));
  c.stopText = el("span");
  c.stop = el("button", { type: "button", class: "btn btn-ghost label-check-stop", onclick: () => leaveCheck(s) }, icon("close"), c.stopText);
  c.hint = el("p", { class: "muted label-check-hint" });
  c.element = el(
    "section",
    { class: "label-check", "aria-labelledby": "label-check-title", hidden: true },
    el("div", { class: "label-check-head" },
      c.title,
      el("div", { class: "label-check-pick" }, c.whichLabel, c.which),
      el("div", { class: "label-check-count" }, c.progressText, el("span", { class: "label-check-bar", "aria-hidden": "true" }, c.fill)),
    ),
    el("div", { class: "label-check-actions" }, c.confirm, c.flag, c.stop),
    c.hint,
  );
  s.check = c;
  s.onFlagged = (change) => afterFlag(s, change);
  s.reviewFilter.element.querySelector(".review-row-upper")?.append(c.button);
  q(s, "#label-layout").before(c.element);
  paintWhich(s);
  paintCheck(s);
  readCheckCounts(s);
}

/**
 * Read again how many labels wait for a check (the count on the "Check labels" button).
 * @param {Object} s - the state of the screen.
 * @returns {Promise<void>} resolves when the count is drawn (a failed read keeps the button without it).
 */
export async function readCheckCounts(s) {
  try {
    s.check.counts = await readMarks(s.project.id, s.project.type);
  } catch (error) {
    if (!(error instanceof ApiError)) {
      throw error;
    }
  }
  if (!s.signal.aborted) {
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
  c.button.title = t("ui.check.open_help");
  c.button.setAttribute("aria-pressed", String(on));
  c.element.hidden = !on;
  if (!on) {
    return;
  }
  c.title.textContent = t("ui.check.title");
  c.whichLabel.textContent = t("ui.check.which");
  c.confirmText.textContent = t("ui.check.confirm");
  c.flagText.textContent = t("ui.check.flag");
  c.flag.title = t("ui.label.keys.flag");
  c.stopText.textContent = t("ui.check.leave");
  c.stop.title = t("ui.check.leave");
  c.stop.setAttribute("aria-label", t("ui.check.leave"));
  c.hint.textContent = t("ui.check.hint");
  const { total } = s.queue.state();
  const all = c.done + total;
  c.progressText.parentElement.hidden = all === 0;  // nothing to walk: the empty state says so
  c.progressText.textContent = t("ui.check.progress", { done: formatNumber(c.done), total: formatNumber(all) });
  c.fill.style.width = `${all === 0 ? 0 : Math.round((c.done * 100) / all)}%`;
  const image = s.queue.current();
  c.confirm.disabled = !image?.label;
  c.flag.disabled = !image;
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
 * Walk the labels to check of a choice from the start: the counter of this walk starts at 0.
 * @param {Object} s - the state of the screen.
 * @param {string} which - `all`, `flagged`, `classes` or `class:<id>`.
 */
export function enterCheck(s, which) {
  s.check.done = 0;
  s.filter = checkFilter(which, s.filter.classIds ?? []);
  s.classIds = s.filter.classIds;
  keepClassesInRoute(s.filter, s.classes);
  s.reviewFilter.set({ segment: null, level: null });
  s.filters.set(s.filter);
  paintWhich(s);
  paintCheck(s);
  s.queue.reload(s.filter);
  refreshSummary(s);  // the counts of the segments are of the classes chosen
}

/**
 * Leave "Check labels" for the labeled images (the classes chosen stay).
 * @param {Object} s - the state of the screen.
 */
export function leaveCheck(s) {
  chooseReview(s, { segment: "labeled", level: null });
  paintCheck(s);
  q(s, "#label-canvas .canvas")?.focus({ preventScroll: true });
}

/**
 * Confirm the label of the image on screen (C, Confirm): it is checked, leaves the walk and the next image opens.
 * @param {Object} s - the state of the screen.
 * @returns {Promise<void>} resolves when the API has answered.
 */
export async function confirmCheck(s) {
  const image = s.queue.current();
  if (isChecking(s) && image?.label) {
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
  if (isChecking(s) && image.label && s.queue.indexOfId(image.id) !== -1) {
    await markChecked(s, image, false);
  }
}

/**
 * Mark the label of an image checked, then take it out of the walk and open the next one. The write comes first, so
 * the next page of the walk never brings the image back; a second press on the same image waits for the first.
 * @param {Object} s - the state of the screen.
 * @param {Object} image - the image of the queue.
 * @param {boolean} say - show "Checked" with Undo (a class change has its own message).
 * @returns {Promise<void>} resolves when the image left the walk (or the API refused).
 */
async function markChecked(s, image, say) {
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
  }
  if (removed?.wasCurrent) {
    await openAt(s, removed.index);
  }
  paintCheck(s);
  readCheckCounts(s);
  if (say) {
    const name = s.byId.get(image.label.class_id)?.name ?? image.label.class_id;
    showToast(t("ui.check.checked", { name }), { kind: "ok", plain: true, group: "check-answer", actionLabel: t("ui.label.undo"), onAction: () => undoCheck(s, image, removed?.index ?? 0), timeout: 6000 });
  }
}

/**
 * Put an image back in the walk at its place and open it (a check undone).
 * @param {Object} s - the state of the screen.
 * @param {Object} image - the image.
 * @param {number} index - its place in the queue.
 */
function putBack(s, image, index) {
  s.check.done = Math.max(0, s.check.done - 1);
  if (isChecking(s) && s.queue.indexOfId(image.id) === -1) {
    s.queue.select(s.queue.restore(image, index));
  }
  paintCheck(s);
}

/**
 * Undo a check (Undo of the toast): the label is not checked any more and the image is back in the walk.
 * @param {Object} s - the state of the screen.
 * @param {Object} image - the image.
 * @param {number} index - its place in the queue before.
 * @returns {Promise<void>} resolves when the API has answered.
 */
async function undoCheck(s, image, index) {
  try {
    await api(`${s.base}/checked/remove`, { method: "POST", body: { ids: [image.id] }, quiet: true });
  } catch (error) {
    if (!(error instanceof ApiError)) {
      throw error;
    }
    showToast(`${t("ui.check.not_saved")} ${errorText(error)}`, { kind: "error" });
    return;
  }
  image.checked_at = null;
  putBack(s, image, index);
  readCheckCounts(s);
}

/**
 * A flag was saved on the screen: in "Check labels" flagging the image on screen opens the next one (it stays not
 * checked, so it is still in the walk) and the focus goes back to the image.
 * @param {Object} s - the state of the screen.
 * @param {{kind: string, ids: string[]}} change - what changed.
 */
function afterFlag(s, change) {
  readCheckCounts(s);
  if (isChecking(s) && change.kind === "add" && change.ids.includes(s.queue.current()?.id)) {
    s.queue.move(1);
    q(s, "#label-canvas .canvas")?.focus({ preventScroll: true });  // C and the class keys work again at once
  }
}

/**
 * Say that nothing (or nothing more) waits for a check here, with the one button that helps: check every label when
 * other labels still wait, else leave "Check labels".
 * @param {Object} s - the state of the screen.
 */
export function showCheckEnd(s) {
  const c = s.check;
  const text = c.done > 0 ? t("ui.check.end", { count: c.done, number: formatNumber(c.done) }) : t("ui.check.empty");
  const others = whichOf(s.filter) !== ALL_LABELED ? (c.counts?.not_checked ?? 0) : 0;
  const action = others > 0
    ? { label: t("ui.check.check_all", { number: formatNumber(others) }), onClick: () => enterCheck(s, ALL_LABELED) }
    : { label: t("ui.check.leave"), onClick: () => leaveCheck(s) };
  showEmptyState(s, text, action);
  paintCheck(s);
}
