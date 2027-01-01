/**
 * "Keep 1 in N" of the Data page: a button of the selection bar, shown while the selection holds frames of a video,
 * that keeps the first frame of each video and then one in every N (in the order of the frames) and excludes the
 * others. The dialog asks the server what a choice of N does before anything changes; the excluded frames stay in the
 * project (the Excluded filter lists them, Restore brings them back) and the toast offers Undo.
 * @module components/data/data-video-thin
 */

import { ApiError, api, errorText } from "../../shell/api.js";
import { Debounce } from "../../shell/debounce.js";
import { openDialog } from "../../shell/dialog.js";
import { el } from "../../shell/dom.js";
import { t } from "../../shell/i18n.js";
import { icon } from "../../shell/icons.js";
import { showToast } from "../../shell/toast.js";
import { refreshData } from "./data-review.js";

/** N the dialog starts with. */
const EVERY_DEFAULT = 3;
const EVERY_MIN = 2;
const EVERY_MAX = 100;
/** Milliseconds to wait after the last change of N before the count is asked again. */
const RECOUNT_DELAY = 250;
const UNDO_MS = 10_000;  // how long the toast offers Undo

/**
 * Add the button to the selection bar.
 * @param {Object} s - the state of the page.
 */
export function buildKeepOneIn(s) {
  const button = el("button", { type: "button", class: "btn btn-secondary btn-sm", id: "selection-thin", hidden: true }, icon("film"), el("span", { "data-i18n": "ui.data.thin.button", text: t("ui.data.thin.button") }));
  button.addEventListener("click", () => openKeepOneIn(s));
  s.q("#selection-bar").insertBefore(button, s.q("#selection-remove"));
}

/**
 * Show the button while the selection may hold frames of a video: a selected image read from a video, or selected
 * images whose page is not read yet (after "Select all").
 * @param {Object} s - the state of the page.
 */
export function paintKeepOneIn(s) {
  const button = s.q("#selection-thin");
  if (!button) {
    return;
  }
  const read = s.grid.selectedImages();
  const unread = s.info.selected > read.length;
  button.hidden = s.info.selected === 0 || (!unread && !read.some((image) => image.video));
}

/**
 * Read N from its field.
 * @param {HTMLInputElement} input - the field.
 * @returns {number|null} N, or null when it is not a whole number from 2 to 100 (the field says so).
 */
function everyOf(input) {
  const every = Number(input.value);
  const ok = input.value.trim() !== "" && Number.isInteger(every) && every >= EVERY_MIN && every <= EVERY_MAX;
  if (ok) {
    input.removeAttribute("aria-invalid");
  } else {
    input.setAttribute("aria-invalid", "true");
  }
  return ok ? every : null;
}

/**
 * Say what the choice of N does.
 * @param {{videos: number, frames: number, kept: number, left_out: number}} answer - the count of the server.
 * @returns {string} the sentence.
 */
export function countText(answer) {
  if (answer.frames === 0) {
    return t("ui.data.thin.none");
  }
  return t("ui.data.thin.count", { frames: answer.frames, videos: answer.videos, kept: answer.kept, left: answer.left_out });
}

/**
 * Ask the server what N does, and show it; an answer that a newer one overtook is dropped.
 * @param {Object} view - the state of the dialog (`s`, `ids`, `input`, `status`, `failure`, `confirm`, `token`).
 * @returns {Promise<void>} resolves when shown.
 */
export async function recount(view) {
  view.failure.textContent = "";
  view.left = 0;
  paintConfirm(view);
  const every = everyOf(view.input);
  if (every === null) {
    view.status.textContent = t("ui.data.thin.invalid");
    return;
  }
  const mine = ++view.token;
  try {
    const answer = await api(`/api/projects/${view.s.project.id}/images/keep-one-in`, { method: "POST", body: { ids: view.ids, every }, quiet: true });
    if (mine === view.token) {
      view.status.textContent = countText(answer);
      view.left = answer.left_out;
      paintConfirm(view);
    }
  } catch (error) {
    if (!(error instanceof ApiError)) {
      throw error;
    }
    if (mine === view.token) {
      view.failure.textContent = errorText(error);
    }
  }
}

/**
 * Write the button that excludes: how many frames go, and off while none would.
 * @param {Object} view - the state of the dialog.
 */
function paintConfirm(view) {
  if (!view.confirm) {
    return;
  }
  view.confirm.disabled = view.left === 0;
  view.confirm.textContent = view.left > 0 ? t("ui.data.thin.confirm", { count: view.left }) : t("ui.data.thin.confirm_none");
}

/**
 * Exclude the frames N leaves out, then offer Undo.
 * @param {Object} view - the state of the dialog.
 * @returns {Promise<boolean|undefined>} false (keeps the dialog open) when N is wrong or the server refused.
 */
export async function applyKeepOneIn(view) {
  const every = everyOf(view.input);
  if (every === null) {
    return false;
  }
  try {
    const done = await api(`/api/projects/${view.s.project.id}/images/keep-one-in`, { method: "POST", body: { ids: view.ids, every, apply: true }, quiet: true });
    view.s.grid.clearSelection();
    refreshData(view.s);
    showToast(t("ui.data.thin.done", { count: done.ids.length }), { kind: "ok", actionLabel: t("ui.label.undo"), timeout: UNDO_MS, onAction: () => undoKeepOneIn(view.s, done.ids) });
    return undefined;
  } catch (error) {
    if (!(error instanceof ApiError)) {
      throw error;
    }
    view.failure.textContent = errorText(error);
    return false;
  }
}

/**
 * Bring the frames just excluded back (the Undo of the toast) and read the page again.
 * @param {Object} s - the state of the page.
 * @param {string[]} ids - the frames.
 * @returns {Promise<void>} resolves when they are back, or when the server refused (said in a toast).
 */
async function undoKeepOneIn(s, ids) {
  try {
    const back = await api(`/api/projects/${s.project.id}/images/restore`, { method: "POST", body: { ids }, quiet: true });
    refreshData(s);
    showToast(t("ui.data.thin.undone", { count: back.ids.length }), { kind: "ok" });
  } catch (error) {
    if (!(error instanceof ApiError)) {
      throw error;
    }
    showToast(errorText(error), { kind: "error" });
  }
}

/**
 * Open the dialog for the selected images.
 * @param {Object} s - the state of the page.
 * @returns {Object} the state of the dialog.
 */
export function openKeepOneIn(s) {
  const input = el("input", { class: "input", id: "thin-every", type: "number", inputmode: "numeric", min: String(EVERY_MIN), max: String(EVERY_MAX), step: "1", value: String(EVERY_DEFAULT) });
  const view = {
    s,
    ids: s.grid.selectedIds(),
    input,
    status: el("p", { class: "thin-count", id: "thin-count", role: "status" }),
    failure: el("p", { class: "field-error", role: "alert" }),
    confirm: null,
    left: 0,
    token: 0,
  };
  const body = el(
    "div",
    { class: "form" },
    el("p", { text: t("ui.data.thin.body") }),
    el("div", { class: "field" }, el("label", { class: "field-label", for: input.id, text: t("ui.data.thin.every") }), input),
    view.status,
    el("p", { class: "muted", text: t("ui.data.thin.restore") }),
    view.failure,
  );
  const later = new Debounce(() => recount(view), RECOUNT_DELAY);
  const dialog = openDialog({
    title: t("ui.data.thin.title"),
    body,
    initialFocus: "#thin-every",
    onClose: () => later.cancel(),
    actions: [{ label: t("ui.data.thin.confirm_none"), kind: "primary", onClick: () => applyKeepOneIn(view) }],
  });
  view.confirm = dialog.element.querySelector(".dialog-foot .btn-primary");
  input.addEventListener("input", () => later.run());
  recount(view);
  return view;
}
