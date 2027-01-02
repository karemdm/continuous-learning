/**
 * The selection of the Data page: what its bar does with the selected images (view, open in Label, set the class,
 * keep to measure, promote, remove, export) and the viewer on an image of the grid.
 * @module components/data/data-selection
 */

import { ApiError, api, errorText } from "../../shell/api.js";
import { openDialog } from "../../shell/dialog.js";
import { el } from "../../shell/dom.js";
import { t } from "../../shell/i18n.js";
import { openImageInLabel } from "../../shell/image-filter.js";
import { showToast } from "../../shell/toast.js";
import { SHAPE_TYPES } from "../../shell/types.js";
import { startBatchLabel } from "../batch-label.js";
import { describeImage } from "../grid/grid-cells.js";
import { createLabelOverlay } from "../label/label-overlay.js";
import { openLightbox } from "../lightbox.js";
import { startPromote } from "../reference-promote.js";
import { startReserveSelected } from "../reserve-dialog.js";
import { readSelectedImages, sendInPieces } from "../selected-images.js";
import { lightboxFlag, stackParts } from "./data-flags.js";
import { openExport } from "./data-menus.js";
import { keepPlace } from "./data-return.js";
import { refreshData } from "./data-review.js";
import { wireSelectionMore } from "./data-selection-more.js";
import { lightboxTags } from "./data-tags.js";
import { openTrash } from "./data-trash.js";

const UNDO_MS = 8000;  // how long the toast of a move to the trash offers Undo

/**
 * Open the lightbox on an image of the grid.
 * @param {Object} s - the state of the page.
 * @param {number} index - its position.
 */
export function openAt(s, index) {
  const { grid, project } = s;
  openLightbox({
    index,
    imageAt: grid.imageAt,
    readAgain: grid.readAgain,
    total: () => grid.state().total,
    loadMore: (index) => grid.loadAt(index),
    onClose: (last) => grid.focusIndex(last),
    describe: (image) => describeImage(image, new Map(s.classes.map((item) => [item.id, item])), SHAPE_TYPES.has(project.type)),
    extra: stackParts(lightboxFlag(s), lightboxTags(s)),
    openInLabel: (image) => openInLabel(s, image),
    marks: createLabelOverlay({ projectId: project.id, type: project.type, classOf: (id) => s.classes.find((item) => item.id === id) ?? null }),
  });
}

/**
 * Open one image on the Label screen: its task, every image listed and that one selected (nothing is edited in Data).
 * The place of the grid is kept, so coming back to Data shows the same filters with that image in view.
 * @param {Object} s - the state of the page.
 * @param {{id: string, task?: number|null}} image - the image.
 */
function openInLabel(s, image) {
  keepPlace(s, image);
  openImageInLabel(s.project.id, image);
}

/**
 * The one image that is selected, as the grid holds it.
 * @param {Object} s - the state of the page.
 * @returns {{id: string, task?: number|null}|undefined} the image (only its id when its page is not read yet).
 */
function selectedOne(s) {
  const [id] = s.grid.selectedIds();
  return id === undefined ? undefined : s.grid.selectedImages()[0] ?? { id, task: null };
}

/**
 * Open the one image that is selected on the Label screen, to review or edit its annotation.
 * @param {Object} s - the state of the page.
 */
function openSelected(s) {
  const image = selectedOne(s);
  if (image) {
    openInLabel(s, image);  // a page not read yet: the Label screen finds it
  }
}

/**
 * Show the one image that is selected in the viewer (as a double click or Enter on it does).
 * @param {Object} s - the state of the page.
 */
function viewSelected(s) {
  const image = selectedOne(s);
  const index = image ? s.grid.indexOf(image.id) : -1;
  openAt(s, index >= 0 ? index : s.grid.activeIndex());
}

/**
 * Remove the selected images from the project.
 * @param {Object} s - the state of the page.
 * @param {string[]} ids - the images.
 * @param {HTMLElement} failure - where the reason goes when the API refuses.
 * @param {boolean} forGood - true to delete for good, false to move the images to the trash.
 * @returns {Promise<boolean|undefined>} false (keeps the dialog open) when the API refused.
 */
async function removeImages(s, ids, failure, forGood) {
  failure.textContent = "";
  try {
    const removed = await sendInPieces(ids, async (piece) => forGood
      ? (await api(`/api/projects/${s.project.id}/images?purge=true`, { method: "DELETE", body: { ids: piece }, quiet: true })).removed
      : (await api(`/api/projects/${s.project.id}/images/trash`, { method: "POST", body: { ids: piece }, quiet: true })).ids);
    s.grid.removeIds(removed);
    s.tasksStale = true;  // the progress waits for the tasks read again: their counts still hold the removed images
    refreshData(s, false);  // the counts leave the removed images out
    window.setTimeout(() => s.grid.state().loaded > 0 && s.grid.focusIndex(s.grid.activeIndex()), 0);  // the button that opened this is gone
    if (forGood) {
      showToast(t("ui.data.remove.done", { count: removed.length }), { kind: "ok" });
    } else {
      showToast(t("ui.data.trash.moved", { count: removed.length }), { kind: "ok", actionLabel: t("ui.label.undo"), timeout: UNDO_MS, onAction: () => untrash(s, removed) });
    }
    return undefined;
  } catch (error) {
    if (!(error instanceof ApiError)) {
      throw error;
    }
    failure.textContent = errorText(error);
    return false;
  }
}

/**
 * Bring the images just moved to the trash back (the Undo of its toast) and read the page again.
 * @param {Object} s - the state of the page.
 * @param {string[]} ids - the images.
 * @returns {Promise<void>} resolves when they are back, or when the API refused (said in a toast).
 */
async function untrash(s, ids) {
  try {
    const back = await sendInPieces(ids, async (piece) => (await api(`/api/projects/${s.project.id}/images/trash/restore`, { method: "POST", body: { ids: piece }, quiet: true })).ids);
    refreshData(s);
    showToast(t("ui.data.trash.restored", { count: back.length }), { kind: "ok" });
  } catch (error) {
    if (!(error instanceof ApiError)) {
      throw error;
    }
    showToast(errorText(error), { kind: "error" });
  }
}

/**
 * Build one choice of the delete dialog: a radio with its label and its hint.
 * @param {HTMLInputElement} input - the radio.
 * @param {string} label - the (already translated) choice.
 * @param {string} hint - what it does.
 * @returns {HTMLElement} the row.
 */
function modeRow(input, label, hint) {
  return el("div", { class: "labeled-listed" }, el("label", { class: "check", for: input.id }, input, el("span", { text: label })), el("p", { class: "muted", text: hint }));
}

/**
 * Ask for the confirmation, then remove the selected images from the project.
 * @param {Object} s - the state of the page.
 */
function confirmRemove(s) {
  const ids = s.grid.selectedIds();
  const failure = el("p", { class: "field-error", role: "alert" });
  const trash = el("input", { type: "radio", name: "remove-mode", id: "remove-mode-trash", checked: true });
  const good = el("input", { type: "radio", name: "remove-mode", id: "remove-mode-good" });
  const body = el("div", { class: "form" }, el("p", { text: t("ui.data.remove.body", { count: ids.length, name: s.project.name }) }), modeRow(trash, t("ui.data.remove.mode_trash"), t("ui.data.remove.mode_trash_hint", { count: ids.length })), modeRow(good, t("ui.data.remove.mode_good"), t("ui.data.remove.mode_good_hint", { count: ids.length })), failure);
  const dialog = openDialog({
    title: t("ui.data.remove.title", { count: ids.length }),
    body,
    actions: [{ label: t("ui.data.remove.confirm_trash"), kind: "danger", onClick: () => removeImages(s, ids, failure, good.checked) }],
  });
  const button = dialog.element.querySelector(".btn-danger");
  body.addEventListener("change", () => {
    button.textContent = t(good.checked ? "ui.data.remove.confirm_good" : "ui.data.remove.confirm_trash");
  });
}

/**
 * Read the page again after images were labelled in a batch: a validated image that no longer matches the filter
 * leaves the grid at once.
 * @param {Object} s - the state of the page.
 * @param {string[]} ids - the images.
 * @param {string} classId - the class they got.
 */
function afterLabeled(s, ids, classId) {
  const { filter } = s;
  const inClasses = (filter.classIds ?? []).length === 0 || filter.classIds.includes(classId);
  const stays = inClasses && (filter.kind === "all" || filter.kind === "labeled" || filter.kind === "class");
  if (!stays) {
    s.grid.removeIds(ids);  // they no longer match the filter on screen: a validated image leaves at once
  }
  refreshData(s, false);  // a labelled reference image leaves the evaluation; a new label is not checked yet
}

/**
 * Open the batch label dialog for the selected images (it needs at least one class).
 * @param {Object} s - the state of the page.
 */
function labelSelected(s) {
  if (s.classes.length === 0) {
    showToast(t("ui.data.selection.no_classes"), { kind: "error" });
    return;
  }
  startBatchLabel({
    project: s.project,
    classes: s.classes,
    grid: s.grid,
    onLabeled: (ids, classId) => afterLabeled(s, ids, classId),
  });
}

/**
 * Give every selected image to an action, also the ones whose page is not read yet (after "Select all").
 * @param {Object} s - the state of the page.
 * @param {Function} start - called with the selected images in full.
 * @returns {Promise<void>} resolves when the action has started (or the images could not be read).
 */
async function withSelection(s, start) {
  const images = await readSelectedImages(s.grid);
  if (images) {
    start(images);
  }
}

/**
 * Wire the buttons of the selection bar.
 * @param {Object} s - the state of the page.
 */
export function wireSelection(s) {
  const { q, grid, project } = s;
  wireSelectionMore(s);
  q("#selection-label").addEventListener("click", () => labelSelected(s));
  q("#selection-reserve").addEventListener("click", () => withSelection(s, (images) => startReserveSelected({ project, images, onDone: () => refreshData(s) })));
  q("#selection-promote").addEventListener("click", () => withSelection(s, (images) => startPromote({ project, images, onDone: () => refreshData(s) })));
  q("#select-all").addEventListener("click", (event) => {
    const { mode } = event.currentTarget.dataset;
    if (mode === "clear") {
      return grid.clearSelection();
    }
    return mode === "matching" ? grid.selectMatching() : grid.selectAll();
  });
  q("#selection-clear").addEventListener("click", () => grid.clearSelection());
  q("#selection-view").addEventListener("click", () => viewSelected(s));
  q("#selection-open").addEventListener("click", () => openSelected(s));
  q("#selection-remove").addEventListener("click", () => confirmRemove(s));
  q("#data-trash").addEventListener("click", () => openTrash(s, () => refreshData(s)));
  q("#data-empty-trash").addEventListener("click", () => openTrash(s, () => refreshData(s)));
  q("#selection-export").addEventListener("click", () => openExport(s, undefined, grid.selectedIds()));
}
