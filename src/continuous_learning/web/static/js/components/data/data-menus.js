/**
 * The menus and buttons of the Data page header: Import (files, folder, labeled dataset), "Add images" in the empty
 * state on a phone, Export, the "more" menu of a phone (Trash and Learn), and the export itself.
 * @module components/data/data-menus
 */

import { registerScopedHotkeys } from "../../shell/hotkeys.js";
import { t } from "../../shell/i18n.js";
import { writeSetting } from "../../shell/store.js";
import { showToast } from "../../shell/toast.js";
import { BOX_TYPES, SHAPE_TYPES } from "../../shell/types.js";
import { cancelExport, followExport } from "../export-card.js";
import { openExportDialog } from "../export-dialog.js";
import { openResultsDialog } from "../results-dialog.js";
import { openTrainingSetDialog } from "../training-set-dialog.js";
import { createMenu } from "../menu.js";
import { labeledEntry, labeledHint, showReport, startImport, startUpload } from "./data-import.js";
import { DISMISSED_EXPORT_KEY } from "./data-state.js";

/**
 * Follow an export until it ends; the card shows every state.
 * @param {Object} s - the state of the page.
 * @param {Object} job - the queued job as the API gave it.
 */
function startExport(s, job) {
  showReport(s, null);
  followExport(job, s.exportCard, s.signal);
}

/**
 * Open the export dialog.
 * @param {Object} s - the state of the page.
 * @param {string} [layout] - the layout to start with.
 * @param {string[]} [selected] - the image ids selected in the grid.
 * @param {Object|null} [task] - export only this task (as the API gave it).
 */
export function openExport(s, layout, selected = [], task = null) {
  openExportDialog({ project: s.project, layout, selected, task, onStarted: (job) => startExport(s, job) });
}

/**
 * Cancel the export that runs, and say so on its card.
 * @param {Object} s - the state of the page.
 * @param {string} jobId - the job.
 */
export function cancelExportJob(s, jobId) {
  s.exportCard.markCancelling();
  cancelExport(jobId).catch(() => showToast(t("ui.error.network"), { kind: "error" }));
}

/**
 * Close the card of an export that ended and remember that it was dismissed.
 * @param {Object} s - the state of the page.
 * @param {string} jobId - the job.
 */
export function dismissExport(s, jobId) {
  writeSetting(DISMISSED_EXPORT_KEY, jobId);
  s.exportCard.hide();
}

/**
 * Give one item of the Export menu.
 * @param {Object} s - the state of the page.
 * @param {string} label - the key of its text.
 * @param {string} layout - the layout the export dialog starts with.
 * @returns {Object} the menu item.
 */
function exportItem(s, label, layout) {
  return { label: t(label), icon: "download", onSelect: () => openExport(s, layout) };
}

/**
 * Give the items of the Export menu for the annotation type of the project, the training set and the results last.
 * @param {Object} s - the state of the page.
 * @returns {Object[]} the menu items.
 */
function exportItems(s) {
  const trainingSet = { label: t("ui.export.menu.training_set"), icon: "download", onSelect: () => openTrainingSetDialog({ project: s.project, onStarted: (job) => startExport(s, job) }) };
  const results = { label: t("ui.export.menu.results"), icon: "download", onSelect: () => openResultsDialog({ project: s.project, selected: s.grid?.selectedIds() ?? [], onStarted: (job) => startExport(s, job) }) };
  if (!BOX_TYPES.has(s.project.type) && !SHAPE_TYPES.has(s.project.type)) {
    return [exportItem(s, "ui.export.menu.folders", "folders"), exportItem(s, "ui.export.menu.csv", "csv"), trainingSet, results];
  }
  const items = [exportItem(s, "ui.export.menu.coco", "coco"), exportItem(s, "ui.export.menu.yolo", "yolo"), exportItem(s, "ui.export.menu.cvat", "cvat")];
  if (BOX_TYPES.has(s.project.type)) {
    items.push(exportItem(s, "ui.export.menu.voc", "voc"));
  }
  items.push(exportItem(s, "ui.export.menu.labelme", "labelme"));
  if (SHAPE_TYPES.has(s.project.type)) {
    items.push(exportItem(s, "ui.export.menu.masks", "masks"), exportItem(s, "ui.export.menu.mask_classes", "mask_classes"));
  }
  items.push(trainingSet, results);
  return items;
}

/**
 * Give the items of the Import menu.
 * @param {Object} s - the state of the page.
 * @returns {Object[]} the menu items: files, folder, labeled dataset.
 */
function importItems(s) {
  return [
    { label: t("ui.data.choose_files"), icon: "upload", onSelect: () => startImport(s, "files") },
    { label: t("ui.data.import_folder"), icon: "folder", onSelect: () => startImport(s, "folder") },
    { label: t(labeledEntry(s)), icon: "tag", onSelect: () => startImport(s, "labeled") },
  ];
}

/**
 * Offer the actions of the Import and Export menus as commands of the page (the command palette lists them; they
 * go away when the person leaves the page). Import waits while an import runs, as its button does.
 * @param {Object} s - the state of the page.
 */
export function registerDataActions(s) {
  const imports = importItems(s).map((_, index) => ({
    id: `data.import.${index}`,
    label: "",
    description: () => `${t("ui.data.import")}: ${importItems(s)[index].label}`,
    handler: () => s.session === null && importItems(s)[index].onSelect(),
  }));
  const exports = exportItems(s).map((_, index) => ({
    id: `data.export.${index}`,
    label: "",
    description: () => `${t("ui.export.menu")}: ${exportItems(s)[index].label}`,
    handler: () => exportItems(s)[index].onSelect(),
  }));
  registerScopedHotkeys([...imports, ...exports], s.signal);
}

/**
 * The "more" menu of a phone: Trash and Learn, whose buttons the header hides there. The Learn item copies the
 * label, the state and the tooltip of the Learn button each time the menu opens.
 * @param {Object} s - the state of the page.
 * @returns {HTMLElement} the menu.
 */
function moreMenu(s) {
  const learnButton = () => s.root.querySelector("#data-learn .learn-button");
  const menu = createMenu({
    label: t("ui.data.more"),
    items: [
      { label: t("ui.data.trash.open"), icon: "trash", onSelect: () => s.root.querySelector("#data-trash").click() },
      { label: "", icon: "sparkle", onSelect: () => learnButton()?.click() },
    ],
  });
  menu.addEventListener(
    "click",
    () => {
      const source = learnButton();
      const item = menu.querySelectorAll("[role='menuitem']")[1];
      item.hidden = !source;
      if (source) {
        item.querySelector("span").textContent = source.querySelector(".learn-label").textContent;
        item.disabled = source.disabled;
        item.title = source.title;
      }
    },
    true,  // before the menu opens
  );
  return menu;
}

/**
 * Build the menus again, in the current language: Import (files, folder, labeled dataset) in the page header,
 * "Add images" in the empty state on a phone, Export, and the "more" menu of a phone (Trash and Learn).
 * @param {Object} s - the state of the page.
 */
export function paintMenus(s) {
  const root = s.root;
  const items = importItems(s);
  for (const holder of root.querySelectorAll("[data-import-menu]")) {
    holder.replaceChildren(createMenu({ label: t("ui.data.import"), text: t("ui.data.import"), iconName: "upload", variant: "primary", size: "md", items }));
  }
  for (const holder of root.querySelectorAll("[data-add-menu]")) {
    holder.replaceChildren(createMenu({ label: t("ui.data.add"), text: t("ui.data.add"), iconName: "plus", variant: "primary", items }));
  }
  for (const holder of root.querySelectorAll("[data-export-menu]")) {
    holder.replaceChildren(createMenu({ label: t("ui.export.menu"), text: t("ui.export.menu"), iconName: "download", size: "md", items: exportItems(s) }));
  }
  for (const holder of root.querySelectorAll("[data-more-menu]")) {
    holder.replaceChildren(moreMenu(s));
  }
  for (const button of root.querySelectorAll("[data-add-menu] .menu > button, [data-import-menu] .menu > button")) {
    button.disabled = s.session !== null;
  }
}

/**
 * Wire the three import buttons and the hidden file input; a project of boxes or of segmentation says so in the
 * caption of the labeled import.
 * @param {Object} s - the state of the page.
 */
export function wireImportButtons(s) {
  s.fileInput = s.q("#file-input");
  for (const button of s.importButtons) {
    button.addEventListener("click", () => startImport(s, button.dataset.import));
    const caption = button.dataset.import === "labeled" && labeledEntry(s) !== "ui.labeled.entry" ? button.querySelector("[data-i18n]") : null;
    if (caption) {
      caption.dataset.i18n = labeledEntry(s); // a project of boxes imports images with boxes, one of segmentation with regions
      caption.textContent = t(labeledEntry(s));
    }
  }
  const hint = s.q("#data-empty [data-i18n^='ui.data.empty.labeled']");
  hint.dataset.i18n = labeledHint(s);  // the hint names the button the type has
  hint.textContent = t(labeledHint(s));
  paintMenus(s);
  s.fileInput.addEventListener("change", () => {
    const files = [...s.fileInput.files];
    s.fileInput.value = "";
    startUpload(s, files);
  });
}
