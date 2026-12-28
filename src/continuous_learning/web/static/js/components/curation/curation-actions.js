/**
 * The action bar of Curation: one primary action, two menus and one destructive menu, in this order:
 * `[×] Label N · View images · Role ▾ (Use as examples, Keep to measure) · More ▾ (Send to review, Open in Images,
 * Save as region, Create tag) · Exclude N ▾` (Restore N in the Excluded check). Each item has a one-line help; an
 * item that would change nothing is disabled with its reason, and one that changes only some images says how many.
 * The role switches ask first and name the consequence. On a phone the bar keeps `[×] Label N · View · ⋯`, and the
 * ⋯ menu, More actions, holds the rest (Role, More, Exclude and Restore). Nothing here runs by itself.
 * @module components/curation/curation-actions
 */

import { ApiError, attempt, errorText } from "../../shell/api.js";
import { openDialog } from "../../shell/dialog.js";
import { el } from "../../shell/dom.js";
import { formatNumber } from "../../shell/format.js";
import { icon } from "../../shell/icons.js";
import { t } from "../../shell/i18n.js";
import { showToast } from "../../shell/toast.js";
import { projectHref } from "../../shell/routes.js";
import { writeSetting } from "../../shell/store.js";
import { isObjectType } from "../../shell/types.js";
import { tabKey } from "../data/data-state.js";
import { startBatchLabel } from "../batch-label.js";
import { FROM_CURATION, FROM_KEY, IDS_MAX } from "../ids-chip.js";
import { barItem, barMenu, selectionNotes, sheetMenu } from "./curation-bar-menus.js";
import {
  excludeImages, readSelectionSummary, restoreImages, sendToReview, switchRole, trashImages,
} from "./curation-api.js";
import { reasonLabel } from "./curation-text.js";
import { keepSelection } from "./map-api.js";
import { UNDO_MS, askTag } from "./regions-actions.js";

const REASONS = ["duplicate", "blurry", "unusable", "off_topic", "other"];
const NO_NOTES = { teach: null, measure: null, review: null };  // before the bar knows what the images hold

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
 * Move images to the trash of the project and tell how many, with an Undo that brings them back.
 * @param {Object} s - the state of the tab.
 * @param {string[]} ids - the images.
 * @param {Function} done - read the screen again (and the page around it).
 * @returns {Promise<void>} resolves when done.
 */
export async function trashNow(s, ids, done) {
  const answer = await attempt(() => trashImages(s.project.id, ids));
  if (answer !== null) {
    showToast(t("ui.data.trash.moved", { count: answer.ids.length }), { kind: "ok", actionLabel: t("ui.label.undo"), timeout: UNDO_MS, onAction: () => untrashNow(s, answer.ids, done) });
    done();
  }
}

/**
 * Bring images back from the trash (the Undo of `trashNow`) and tell how many.
 * @param {Object} s - the state of the tab.
 * @param {string[]} ids - the images.
 * @param {Function} done - read the screen again (and the page around it).
 * @returns {Promise<void>} resolves when done.
 */
async function untrashNow(s, ids, done) {
  const back = await attempt(() => trashImages(s.project.id, ids, true));
  if (back !== null) {
    showToast(t("ui.data.trash.restored", { count: back.ids.length }), { kind: "ok" });
    done();
  }
}

/**
 * Bring images back and tell how many.
 * @param {Object} s - the state of the tab.
 * @param {string[]|null} ids - the images, or null for every excluded image of the scope (`s.task`).
 * @param {Function} done - read the screen again.
 * @returns {Promise<void>} resolves when done.
 */
export async function restoreNow(s, ids, done) {
  const answer = await attempt(() => restoreImages(s.project.id, ids, s.task));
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
  const progress = el("p", { class: "muted", role: "status" });
  openDialog({
    title: role === "measure" ? t("ui.curation.role_measure_title") : t("ui.curation.role_teach_title"),
    body: el("div", { class: "form" }, ...lines, progress, failure),
    actions: [{ label: role === "measure" ? t("ui.curation.keep_measure") : t("ui.curation.teach_with"), kind: "danger", onClick: () => applyRole(s, ids, role, preview.changes, { failure, progress }, done) }],
  });
}

/**
 * Say how many images the role switch has done.
 * @param {HTMLElement} place - where it is written.
 * @param {number} done - the images done.
 * @param {number} total - the images asked.
 */
function paintRoleProgress(place, done, total) {
  place.textContent = t("ui.curation.role_progress", { done: formatNumber(done), total: formatNumber(total) });
}

/**
 * Make the role switch the person confirmed.
 * @param {Object} s - the state of the tab.
 * @param {string[]} ids - the images.
 * @param {string} role - `teach` or `measure`.
 * @param {number} changes - how many images change (for the message).
 * @param {{failure: HTMLElement, progress: HTMLElement}} places - where a refusal and the progress are written.
 * @param {Function} done - read the screen again.
 * @returns {Promise<boolean|undefined>} false keeps the dialog open after a refusal.
 */
async function applyRole(s, ids, role, changes, { failure, progress }, done) {
  failure.textContent = "";
  try {
    await switchRole(s.project.id, s.project.type, ids, role, true, (count) => paintRoleProgress(progress, count, ids.length));
  } catch (error) {
    if (!(error instanceof ApiError)) {
      throw error;
    }
    progress.textContent = "";
    failure.textContent = errorText(error);
    return false;
  }
  showToast(t("ui.curation.role_done", { count: changes }), { kind: "ok" });
  done();
  return undefined;
}

/**
 * Give the saved entry that holds exactly these images: the region chosen on the map when they are all of it (and
 * no task narrows the scope), else the selection kept for Images, which replaces the one kept before (it is not a
 * region of the list).
 * @param {Object} s - the state of the tab.
 * @param {string[]} ids - the images.
 * @returns {Promise<{id: string}|null>} the entry, or null when it could not be kept (the message is shown).
 */
async function regionHolding(s, ids) {
  const chosen = s.map.m.chosenRegions.size === 1 ? s.regions.find((region) => s.map.m.chosenRegions.has(region.id)) : undefined;
  const held = new Set(chosen?.ids ?? []);
  if (chosen && s.task === null && chosen.count === ids.length && ids.every((id) => held.has(id))) {
    return chosen;
  }
  return attempt(() => keepSelection(s.project.id, { ids, task: s.task, type: s.project.type }));
}

/**
 * Show the images in the Images tab of Data (the list opens filtered to them). The address holds their ids, marked
 * as a Curation selection, or a saved entry when they are more than it can hold.
 * @param {Object} s - the state of the tab.
 * @param {string[]} ids - the images.
 * @returns {Promise<void>} resolves when the Images tab opens (or the selection could not be kept).
 */
async function showInImages(s, ids) {
  const region = ids.length > IDS_MAX ? await regionHolding(s, ids) : null;
  if (ids.length > IDS_MAX && region === null) {
    return;
  }
  writeSetting(tabKey(s.project.id), "images");
  window.location.hash = projectHref(s.project.id, "data", null, null, region ? { region: region.id } : { ids: ids.join(","), [FROM_KEY]: FROM_CURATION });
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
 * Read what the images the bar acts on hold (the whole selection is known already; a part ticked in the grid is
 * read), to say which items change nothing.
 * @param {Object} s - the state of the tab.
 * @param {string[]} ids - the images.
 * @returns {Promise<Object|null>} the summary, or null when it could not be read (every item stays enabled).
 */
async function summaryOf(s, ids) {
  if (s.summary && ids.length === s.ids.length) {
    return s.summary;
  }
  try {
    return (await readSelectionSummary(s.project.id, s.project.type, ids, s.task)).summary;
  } catch (error) {
    if (!(error instanceof ApiError)) {
      throw error;
    }
    return null;
  }
}

/**
 * Fill a menu of the bar with its items, then again with their notes once it knows what the images hold.
 * @param {Object} s - the state of the tab.
 * @param {string[]} ids - the images.
 * @param {Function} itemsOf - gives the items for the notes (`selectionNotes`, or empty ones before the read).
 * @param {HTMLElement} panel - the panel of the menu.
 * @param {Function} close - closes the menu.
 * @returns {Promise<void>} resolves when the notes are drawn.
 */
async function fillMenu(s, ids, itemsOf, panel, close) {
  panel.replaceChildren(...itemsOf(NO_NOTES).map((item) => barItem(item, close)));
  const summary = await summaryOf(s, ids);
  if (summary === null || panel.hidden) {
    return;
  }
  const focused = panel.contains(document.activeElement);
  panel.replaceChildren(...itemsOf(selectionNotes(summary)).map((item) => barItem(item, close)));
  if (focused) {
    panel.querySelector(".popover-item:not([disabled])")?.focus();
  }
}

/**
 * Give the items of the Role menu.
 * @param {Object} s - the state of the tab.
 * @param {Object} hooks - the hooks of the bar.
 * @param {Object} notes - the notes of the items (see `selectionNotes`).
 * @returns {Object[]} the items.
 */
function roleItems(s, hooks, notes) {
  return [
    { icon: "check", text: t("ui.curation.teach_with"), help: t("ui.curation.bar.teach_help"), note: notes.teach, onSelect: () => askRole(s, hooks.ids(), "teach", hooks.reload) },
    { icon: "lock", text: t("ui.curation.keep_measure"), help: t("ui.curation.bar.measure_help"), note: notes.measure, onSelect: () => askRole(s, hooks.ids(), "measure", hooks.reload) },
  ];
}

/**
 * Ask for the name of a new tag and put it on the selected images.
 * @param {Object} s - the state of the tab.
 * @param {string[]} ids - the images.
 */
function tagSelection(s, ids) {
  askTag(s, ids, { title: t("ui.curation.bar.create_tag"), body: t("ui.curation.bar.tag_body", { count: ids.length }), label: t("ui.curation.bar.create_tag") });
}

/**
 * Give the items of the More menu.
 * @param {Object} s - the state of the tab.
 * @param {Object} hooks - the hooks of the bar.
 * @param {Object} notes - the notes of the items (see `selectionNotes`).
 * @returns {Object[]} the items.
 */
function moreItems(s, hooks, notes) {
  return [
    { icon: "queue", text: t("ui.curation.send_review"), help: t("ui.curation.bar.review_help"), note: notes.review, onSelect: () => reviewNow(s, hooks.ids()) },
    { icon: "image", text: t("ui.curation.show_images"), help: t("ui.curation.bar.open_images_help"), onSelect: () => showInImages(s, hooks.ids()) },
    { icon: "bookmark", text: t("ui.curation.bar.save_region"), help: t("ui.curation.bar.save_region_help"), onSelect: () => hooks.saveRegion() },
    { icon: "tag", text: t("ui.curation.bar.create_tag"), help: t("ui.curation.bar.create_tag_help"), onSelect: () => tagSelection(s, hooks.ids()) },
  ];
}

/**
 * Build the Exclude menu (red), its help in the tooltip.
 * @param {Object} s - the state of the tab.
 * @param {Object} hooks - the hooks of the bar.
 * @param {number} count - how many images it acts on.
 * @returns {HTMLElement} the menu.
 */
function excludeMenu(s, hooks, count) {
  const fill = (panel, close) => panel.replaceChildren(...excludeParts(s, hooks, close));
  return barMenu({ text: t("ui.curation.exclude", { count }), label: t("ui.curation.exclude_label"), kind: "danger", title: t("ui.curation.bar.exclude_help"), name: "cur-bar-exclude", fill });
}

/**
 * Give the parts of the Exclude menu: its help on top, then one item per reason.
 * @param {Object} s - the state of the tab.
 * @param {Object} hooks - the hooks of the bar.
 * @param {Function} close - closes the menu.
 * @returns {HTMLElement[]} the parts.
 */
function excludeParts(s, hooks, close) {
  const items = REASONS.map((reason) => barItem({ icon: "minus", text: reasonLabel(reason), danger: true, onSelect: () => excludeNow(s, hooks.ids(), reason, hooks.reload) }, close));
  return [el("p", { class: "cur-options-line", text: t("ui.curation.exclude_label") }), el("p", { class: "muted cur-options-help", text: t("ui.curation.bar.exclude_help") }), ...items];
}

/**
 * Give the parts of the More actions menu of the phone: Role, More, Restore (in the Excluded check) and Exclude.
 * @param {Object} s - the state of the tab.
 * @param {Object} hooks - the hooks of the bar.
 * @param {Object} notes - the notes of the items (see `selectionNotes`).
 * @param {Function} close - closes the menu.
 * @returns {HTMLElement[]} the parts.
 */
function sheetParts(s, hooks, notes, close) {
  const restore = { icon: "undo", text: t("ui.curation.restore_n", { count: hooks.ids().length }), help: t("ui.curation.bar.restore_help"), onSelect: () => restoreNow(s, hooks.ids(), hooks.reload) };
  const items = [...roleItems(s, hooks, notes), ...moreItems(s, hooks, notes), ...(s.check === "excluded" ? [restore] : [])];
  return [...items.map((item) => barItem(item, close)), ...excludeParts(s, hooks, close)];
}

/**
 * Fill the More actions menu, then again with the notes of its items once it knows what the images hold.
 * @param {Object} s - the state of the tab.
 * @param {Object} hooks - the hooks of the bar.
 * @param {HTMLElement} panel - the panel of the menu.
 * @param {Function} close - closes the menu.
 * @returns {Promise<void>} resolves when the notes are drawn.
 */
async function fillSheet(s, hooks, panel, close) {
  panel.replaceChildren(...sheetParts(s, hooks, NO_NOTES, close));
  const summary = await summaryOf(s, hooks.ids());
  if (summary !== null && !panel.hidden) {
    panel.replaceChildren(...sheetParts(s, hooks, selectionNotes(summary), close));
  }
}

/**
 * Build one button of the bar, its help in the tooltip.
 * @param {string} text - its text.
 * @param {string} kind - `primary` or `secondary`.
 * @param {string} help - what it does, in one line.
 * @param {Function} onClick - what it does.
 * @returns {HTMLElement} the button.
 */
function actionButton(text, kind, help, onClick) {
  return el("button", { type: "button", class: `btn btn-${kind}`, text, title: help, onclick: onClick });
}

/**
 * Build View images, which reads View on a phone.
 * @param {Object} hooks - the hooks of the bar.
 * @returns {HTMLElement} the button.
 */
function viewButton(hooks) {
  const long = el("span", { class: "cur-view-long", text: t("ui.curation.bar.view_images") });
  const short = el("span", { class: "cur-view-short", text: t("ui.curation.bar.view_short") });
  return el("button", { type: "button", class: "btn btn-secondary", title: t("ui.curation.bar.view_images_help"), onclick: () => hooks.view() }, long, short);
}

/**
 * Draw the bar for the number of images now selected.
 * @param {Object} s - the state of the tab.
 * @param {Object} hooks - the hooks of the bar (see `createActionBar`).
 * @param {HTMLElement} bar - the bar.
 */
function paintBar(s, hooks, bar) {
  const count = hooks.ids().length;
  const clear = el("button", { type: "button", class: "btn btn-icon btn-secondary cur-clear", "aria-label": t("ui.curation.map.clear"), title: t("ui.curation.map.clear"), "aria-keyshortcuts": "Escape", onclick: () => hooks.clear() }, icon("close"));
  const role = barMenu({ text: t("ui.curation.bar.role"), label: t("ui.curation.bar.role"), name: "cur-bar-role", fill: (panel, close) => fillMenu(s, hooks.ids(), (notes) => roleItems(s, hooks, notes), panel, close) });
  const more = barMenu({ text: t("ui.curation.bar.more"), label: t("ui.curation.bar.more"), name: "cur-bar-more", fill: (panel, close) => fillMenu(s, hooks.ids(), (notes) => moreItems(s, hooks, notes), panel, close) });
  const restore = s.check === "excluded" ? actionButton(t("ui.curation.restore_n", { count }), "secondary", t("ui.curation.bar.restore_help"), () => restoreNow(s, hooks.ids(), hooks.reload)) : null;
  restore?.classList.add("cur-restore");
  const buttons = [
    clear,
    isObjectType(s.project.type) ? null : actionButton(t("ui.curation.label_n", { count }), "primary", t("ui.curation.bar.label_help"), () => labelNow(s, hooks)),  // objects are drawn in Label
    hooks.view ? viewButton(hooks) : null,  // in the gallery a click on an image already opens it
    role,
    more,
    excludeMenu(s, hooks, count),
    restore,
    sheetMenu(t("ui.curation.bar.more_actions"), (panel, close) => fillSheet(s, hooks, panel, close)),
  ];
  bar.replaceChildren(...buttons.filter(Boolean));
  bar.hidden = count === 0;
}

/**
 * Build the action bar.
 * @param {Object} s - the state of the tab.
 * @param {Object} hooks - what the bar needs from the tab: `ids()` (the images it acts on), `grid`, `reload()`,
 *   `clear()` (the × that clears the selection, as Esc on the map does), `view()` (opens the gallery; absent
 *   in the gallery itself, where a click on an image opens it) and `saveRegion()` (saves the selection as a
 *   region).
 * @returns {{element: HTMLElement, paint: Function}} the bar and the function that redraws it.
 */
export function createActionBar(s, hooks) {
  const bar = el("div", { class: "cur-actions", role: "toolbar", "aria-label": t("ui.curation.actions_label"), hidden: true });
  return { element: bar, paint: () => paintBar(s, hooks, bar) };
}
