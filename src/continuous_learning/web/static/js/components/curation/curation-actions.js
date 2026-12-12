/**
 * The action bar of Curation: what a person can do with the images selected (label, show in Images, send to
 * review, keep to measure, teach with, exclude, restore). Each button says how many images it touches; the ones
 * that change the measure ask first and name the consequence. Nothing here runs by itself.
 * @module components/curation/curation-actions
 */

import { ApiError, errorText } from "../../shell/api.js";
import { openDialog } from "../../shell/dialog.js";
import { el } from "../../shell/dom.js";
import { icon } from "../../shell/icons.js";
import { t } from "../../shell/i18n.js";
import { showToast } from "../../shell/toast.js";
import { projectHref } from "../../shell/routes.js";
import { writeSetting } from "../../shell/store.js";
import { startBatchLabel } from "../batch-label.js";
import { createMenu } from "../menu.js";
import { excludeImages, restoreImages, sendToReview, switchRole } from "./curation-api.js";
import { reasonLabel } from "./curation-text.js";

const REASONS = ["duplicate", "blurry", "unusable", "off_topic", "other"];
const DATA_TAB_KEY = "data_tab";

/**
 * Run a call and report a refusal in a toast.
 * @param {Function} call - the call to run.
 * @returns {Promise<Object|null>} the answer, or null after a refusal (already shown).
 */
async function attempt(call) {
  try {
    return await call();
  } catch (error) {
    if (!(error instanceof ApiError)) {
      throw error;
    }
    showToast(errorText(error), { kind: "error" });
    return null;
  }
}

/**
 * Exclude images and tell how many.
 * @param {Object} s - the state of the tab.
 * @param {string[]} ids - the images.
 * @param {string} reason - why.
 * @param {Function} done - read the screen again.
 * @returns {Promise<void>} resolves when done.
 */
export async function excludeNow(s, ids, reason, done) {
  const answer = await attempt(() => excludeImages(s.project.id, ids, reason));
  if (answer !== null) {
    showToast(t("ui.curation.excluded_done", { count: answer.ids.length }), { kind: "ok" });
    done();
  }
}

/**
 * Bring images back and tell how many.
 * @param {Object} s - the state of the tab.
 * @param {string[]} ids - the images.
 * @param {Function} done - read the screen again.
 * @returns {Promise<void>} resolves when done.
 */
export async function restoreNow(s, ids, done) {
  const answer = await attempt(() => restoreImages(s.project.id, ids));
  if (answer !== null) {
    showToast(t("ui.curation.restored_done", { count: answer.ids.length }), { kind: "ok" });
    done();
  }
}

/**
 * Send the selection to the review queue and say how many could go.
 * @param {Object} s - the state of the tab.
 * @param {string[]} ids - the images.
 * @returns {Promise<void>} resolves when done.
 */
async function reviewNow(s, ids) {
  const answer = await attempt(() => sendToReview(s.project.id, s.project.type, ids));
  if (answer !== null) {
    showToast(t("ui.curation.review_done", { queued: answer.queued, skipped: answer.skipped.length }), { kind: "ok" });
  }
}

/**
 * Ask before switching the role of images, naming what it changes, then do it.
 * @param {Object} s - the state of the tab.
 * @param {string[]} ids - the images.
 * @param {string} role - `teach` or `measure`.
 * @param {Function} done - read the screen again.
 * @returns {Promise<void>} resolves when the dialog is open (or the server refused).
 */
async function askRole(s, ids, role, done) {
  const preview = await attempt(() => switchRole(s.project.id, s.project.type, ids, role, false));
  if (preview === null) {
    return;
  }
  if (preview.changes === 0) {
    showToast(t("ui.curation.role_nothing"), { kind: "ok" });
    return;
  }
  const lines = [
    el("p", { text: role === "measure" ? t("ui.curation.role_measure_body", { count: preview.changes }) : t("ui.curation.role_teach_body", { count: preview.changes }) }),
    preview.versions.length > 0 ? el("p", { class: "muted", text: t("ui.curation.role_versions", { count: preview.versions.length }) }) : null,
  ];
  const failure = el("p", { class: "field-error", role: "alert" });
  openDialog({
    title: role === "measure" ? t("ui.curation.role_measure_title") : t("ui.curation.role_teach_title"),
    body: el("div", { class: "form" }, ...lines, failure),
    actions: [{ label: role === "measure" ? t("ui.curation.keep_measure") : t("ui.curation.teach_with"), kind: "danger", onClick: () => applyRole(s, ids, role, preview.changes, failure, done) }],
  });
}

/**
 * Make the role switch the person confirmed.
 * @param {Object} s - the state of the tab.
 * @param {string[]} ids - the images.
 * @param {string} role - `teach` or `measure`.
 * @param {number} changes - how many images change (for the message).
 * @param {HTMLElement} failure - where a refusal is written.
 * @param {Function} done - read the screen again.
 * @returns {Promise<boolean|undefined>} false keeps the dialog open after a refusal.
 */
async function applyRole(s, ids, role, changes, failure, done) {
  try {
    await switchRole(s.project.id, s.project.type, ids, role, true);
  } catch (error) {
    if (!(error instanceof ApiError)) {
      throw error;
    }
    failure.textContent = errorText(error);
    return false;
  }
  showToast(t("ui.curation.role_done", { count: changes }), { kind: "ok" });
  done();
  return undefined;
}

/**
 * Show the images in the Images tab of Data (the list opens filtered to them).
 * @param {Object} s - the state of the tab.
 * @param {string[]} ids - the images.
 */
function showInImages(s, ids) {
  writeSetting(DATA_TAB_KEY, "images");
  window.location.hash = projectHref(s.project.id, "data", null, null, { ids: ids.join(",") });
}

/**
 * Label the selection with a class (the same picker as the Images grid).
 * @param {Object} s - the state of the tab.
 * @param {Object} hooks - what the bar needs from the tab.
 */
function labelNow(s, hooks) {
  if (hooks.grid.selectedIds().length === 0) {
    hooks.grid.selectAll();
  }
  startBatchLabel({ project: s.project, classes: s.classes, grid: hooks.grid, onLabeled: hooks.reload });
}

/**
 * Build one button of the bar.
 * @param {string} text - its text.
 * @param {string} kind - `primary` or `secondary`.
 * @param {Function} onClick - what it does.
 * @returns {HTMLElement} the button.
 */
function actionButton(text, kind, onClick) {
  return el("button", { type: "button", class: `btn btn-${kind}`, text, onclick: onClick });
}

/**
 * Draw the buttons of the bar for the number of images now selected.
 * @param {Object} s - the state of the tab.
 * @param {Object} hooks - what the bar needs from the tab: `ids()`, `grid`, `reload()` and `clear()`.
 * @param {HTMLElement} bar - the bar.
 */
function paintBar(s, hooks, bar) {
  const count = hooks.ids().length;
  const items = REASONS.map((reason) => ({ label: reasonLabel(reason), icon: "minus", onSelect: () => excludeNow(s, hooks.ids(), reason, hooks.reload) }));
  const exclude = createMenu({ label: t("ui.curation.exclude_label"), text: t("ui.curation.exclude", { count }), iconName: "minus", items });
  const clear = el("button", { type: "button", class: "btn btn-icon btn-secondary cur-clear", "aria-label": t("ui.curation.map.clear"), title: t("ui.curation.map.clear"), "aria-keyshortcuts": "Escape", onclick: () => hooks.clear() }, icon("close"));
  const buttons = [
    clear,
    actionButton(t("ui.curation.label_n", { count }), "primary", () => labelNow(s, hooks)),
    actionButton(t("ui.curation.show_images"), "secondary", () => showInImages(s, hooks.ids())),
    actionButton(t("ui.curation.send_review"), "secondary", () => reviewNow(s, hooks.ids())),
    actionButton(t("ui.curation.keep_measure"), "secondary", () => askRole(s, hooks.ids(), "measure", hooks.reload)),
    actionButton(t("ui.curation.teach_with"), "secondary", () => askRole(s, hooks.ids(), "teach", hooks.reload)),
    exclude,
    s.check === "excluded" ? actionButton(t("ui.curation.restore_n", { count }), "secondary", () => restoreNow(s, hooks.ids(), hooks.reload)) : null,
  ];
  bar.replaceChildren(...buttons.filter(Boolean));
  for (const control of bar.querySelectorAll("button")) {
    control.disabled = count === 0;
  }
  bar.hidden = count === 0;
}

/**
 * Build the action bar.
 * @param {Object} s - the state of the tab.
 * @param {Object} hooks - what the bar needs from the tab: `ids()` (the images it acts on), `grid`, `reload()` and
 *   `clear()` (the × that clears the selection, as Esc on the map does).
 * @returns {{element: HTMLElement, paint: Function}} the bar and the function that redraws it.
 */
export function createActionBar(s, hooks) {
  const bar = el("div", { class: "cur-actions", role: "toolbar", "aria-label": t("ui.curation.actions_label"), hidden: true });
  return { element: bar, paint: () => paintBar(s, hooks, bar) };
}
