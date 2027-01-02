/**
 * The tags of the Data page: the tag filter next to "By class", the Tags button of the selection bar (a dialog to
 * add, remove and rename the tags of the selected images), the tag panel of the viewer and the chip on each tile.
 * A change made in one place is written into the images already on screen, so every tile shows it at once.
 * @module components/data/data-tags
 */

import { openDialog } from "../../shell/dialog.js";
import { el } from "../../shell/dom.js";
import { t } from "../../shell/i18n.js";
import { icon } from "../../shell/icons.js";
import { applyTagChange, paintTileTags } from "../image-tags.js";
import { readSelectedImages } from "../selected-images.js";
import { createTagEditor } from "../tag-editor.js";
import { NO_TAGS, createTagFilter, renameChosen } from "../tag-filter.js";
import { addToMore } from "./data-selection-more.js";
import { gridScope } from "./data-state.js";

/**
 * Build the tag filter (in the row of "By class") and the Tags button of the selection bar.
 * @param {Object} s - the state of the page.
 */
export function buildTags(s) {
  const { q, project } = s;
  s.tagFilter = createTagFilter({ projectId: project.id, onChange: (chosen) => setTags(s, chosen) });
  s.tagFilter.set(s.tags);
  const row = q("#data-class-filters .data-filter-row");
  row.insertBefore(s.tagFilter.element, s.legend.element);
  const label = t("ui.tags.button");
  const button = el("button", { type: "button", class: "btn btn-secondary btn-sm", id: "selection-tags", title: t("ui.tags.tooltip"), "data-i18n-title": "ui.tags.tooltip", "aria-label": label }, icon("tag"), el("span", { class: "selection-tags-text", text: label }));
  button.addEventListener("click", () => openSelectionTags(s));
  addToMore(s, button);
}

/**
 * Open the dialog with the tags of the selected images: what a tag is on top, then the editor, or with nothing
 * selected how to start. The images not read yet (after "Select all") are read first.
 * @param {Object} s - the state of the page.
 * @returns {Promise<void>} resolves when the dialog is open.
 */
async function openSelectionTags(s) {
  const images = await readSelectedImages(s.grid);
  if (!images) {
    return;
  }
  if (images.length === 0) {
    openDialog({ title: t("ui.tags.title"), body: el("div", { class: "form" }, el("p", { class: "muted", text: t("ui.tags.help") }), el("p", { class: "tags-no-selection", text: t("ui.tags.no_selection") })) });
    return;
  }
  const editor = createTagEditor({ projectId: s.project.id, onChange: (change) => onTagChange(s, change) });
  editor.show(images);
  const body = el("div", { class: "form" }, el("p", { class: "muted", text: t("ui.tags.help") }), editor.element);
  openDialog({ title: t("ui.tags.dialog_title", { count: images.length }), body, initialFocus: ".tag-input" });
}

/**
 * Make the tag panel of the viewer: the tags of the image shown, which can be added, removed and renamed there.
 * @param {Object} s - the state of the page.
 * @returns {{element: HTMLElement, show: Function}} the panel; `show(image)` draws the tags of an image.
 */
export function lightboxTags(s) {
  const editor = createTagEditor({ projectId: s.project.id, onChange: (change) => onTagChange(s, change) });
  const element = el("section", { class: "lightbox-tags", "aria-label": t("ui.tags.title") }, editor.element);
  return { element, show: (image) => editor.show(image ? [image] : []) };
}

/**
 * Show a change of tags on the page: the images already read and their tiles, the counts of the filter (a tag of
 * the filter that is renamed takes its new name there) and, when the filter uses tags, the list again (an image may
 * no longer match).
 * @param {Object} s - the state of the page.
 * @param {{kind: string, ids?: string[], name: string, to?: string}} change - what changed.
 */
export function onTagChange(s, change) {
  const { grid } = s;
  const loaded = grid.loadedImages();
  applyTagChange(loaded, change);
  for (const image of loaded) {
    const cell = grid.element.querySelector(`[data-id="${CSS.escape(image.id)}"]`);
    if (cell) {
      paintTileTags(cell, image);
    }
  }
  const renamed = renameChosen(s.tags, change);
  if (renamed !== s.tags) {  // a tag of the filter was renamed: the filter follows the new name
    s.tags = renamed;
    s.tagFilter?.set(renamed);
  }
  if (change.kind === "rename") {
    s.followTagRename?.();  // the views that use the tag follow it on the server: read them again
  }
  s.tagFilter?.reload();
  if (s.tags.names.length > 0) {
    s.grid.setScope(gridScope(s, s.scope));
  }
}

/**
 * Filter the list by tags.
 * @param {Object} s - the state of the page.
 * @param {{names: string[], mode: string}} chosen - the tags and `any` or `all`.
 */
export function setTags(s, chosen) {
  s.tags = { names: [...chosen.names], mode: chosen.mode };
  s.grid.setScope(gridScope(s, s.scope));
}

/**
 * Take the tag filter away (the button of an empty list).
 * @param {Object} s - the state of the page.
 */
export function clearTags(s) {
  s.tagFilter?.set(NO_TAGS);
  setTags(s, NO_TAGS);
}
