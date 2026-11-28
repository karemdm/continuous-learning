/**
 * The Data page of one project: the import buttons and drop zone, the progress card, the report, the export menu
 * and its card, the filters, the selection bar and the image grid, tied together.
 *
 * The markup comes from `<template id="view-data">`; this module fills and drives it. Only one import runs at
 * a time per project, so the import buttons are disabled with a visible reason while one runs. Everything
 * listens with the `signal`, so leaving the page stops the polling, the drop zone and the observers.
 * @module components/data-library
 */

import { ApiError, api, errorText } from "../shell/api.js";
import { openDialog } from "../shell/dialog.js";
import { el } from "../shell/dom.js";
import { formatNumber } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { ALL, takeRequestedFilter } from "../shell/image-filter.js";
import { readSetting, writeSetting } from "../shell/store.js";
import { showToast } from "../shell/toast.js";
import { startBatchLabel } from "./batch-label.js";
import { filesFromDrop, hasFiles } from "./dropped-files.js";
import { createFilterBar } from "./filter-bar.js";
import { folderDialog } from "./folder-dialog.js";
import { cancelExport, createExportCard, findExports, followExport } from "./export-card.js";
import { openExportDialog } from "./export-dialog.js";
import { createImageGrid } from "./image-grid.js";
import { createImportCard } from "./import-card.js";
import { createImportReport } from "./import-report.js";
import { findImports, reportFromJob, trackJob, uploadFiles } from "./import-session.js";
import { openLabeledImport } from "./labeled-dialog.js";
import { openLightbox } from "./lightbox.js";
import { createMenu } from "./menu.js";

const SIZE_KEY = "thumb_size";
const DISMISSED_KEY = "dismissed_import";
const MASKS_KEY = "import_folder_masks";  // shared with the folder dialog: one remembered choice
const DISMISSED_EXPORT_KEY = "dismissed_export";

/**
 * Mount the Data page of a project.
 * @param {HTMLElement} root - the page (the cloned `view-data` template).
 * @param {{id: string, name: string}} project - the project.
 * @param {AbortSignal} signal - aborted when the person leaves the page.
 * @returns {Promise<void>} resolves when the first page of images (or the running import) is shown.
 */
export async function mountLibrary(root, project, signal) {
  const q = (selector) => root.querySelector(selector);
  const importButtons = [...root.querySelectorAll("[data-import]")];
  let classes = project.classes ?? [];
  const asked = takeRequestedFilter(project.id);  // "Show these images" of the class panel
  let filter = asked !== null && classes.some((item) => item.id === asked.classId) ? asked : ALL;
  let session = null;
  let info = { total: 0, loaded: 0, selected: 0, hasMore: false, loading: true, failed: false };
  let shownReport = null;
  let settled = false;  // the first answer of the grid has arrived

  const progress = createImportCard({ onCancel: () => session?.cancel().catch(() => showToast(t("ui.error.network"), { kind: "error" })) });
  q("#data-progress").append(progress.element);
  const grid = createImageGrid({
    projectId: project.id,
    classes,
    signal,
    onChange: (next) => {
      info = next;
      paint();
    },
    onOpen: (index) => openAt(index),
  });
  q("#data-grid").append(grid.element);
  const exportCard = createExportCard({
    onCancel: (jobId) => {
      exportCard.markCancelling();
      cancelExport(jobId).catch(() => showToast(t("ui.error.network"), { kind: "error" }));
    },
    onDismiss: (jobId) => {
      writeSetting(DISMISSED_EXPORT_KEY, jobId);
      exportCard.hide();
    },
  });
  q("#data-export").append(exportCard.element);

  /**
   * Write the texts that depend on the state: the count, the selection bar and which blocks are visible.
   */
  function paint() {
    const { total, loaded, selected, loading, failed } = info;
    settled = settled || !loading;
    const bare = total === 0 && filter.kind === "all" && !failed;  // nothing to list (yet): no library, no filters
    const empty = settled && bare && session === null && !loading;
    q("#data-loading").hidden = settled;
    q("#data-empty").hidden = !empty;
    q("#data-library").hidden = !settled || bare;
    q("#data-actions").hidden = !settled || empty;
    q("#upload-masks-row").hidden = !settled;
    q("#library-nomatch").hidden = !(total === 0 && filter.kind !== "all" && !loading);
    q("#library-count").textContent =
      total === 0 ? t("ui.data.count", { count: 0 }) : t("ui.data.showing", { shown: loaded, count: total });
    const allShown = loaded > 0 && selected === loaded;
    const selectAll = q("#select-all");
    selectAll.textContent = t("ui.data.selection.select_all", { count: formatNumber(loaded) });
    selectAll.disabled = loaded === 0 || allShown;
    q("#selection-count").textContent = selected > 0 ? t("ui.data.selection.count", { count: selected }) : t("ui.data.selection.hint");
    q("#selection-bar").classList.toggle("has-selection", selected > 0);
    q("#selection-open").hidden = selected !== 1;
    q("#selection-clear").hidden = selected === 0;
    q("#selection-remove").hidden = selected === 0;
    q("#selection-export").hidden = selected === 0;
    q("#selection-export-text").textContent = t("ui.export.selection", { count: selected });
    q("#selection-label").hidden = selected === 0;
    q("#selection-label-text").textContent = t("ui.data.selection.label_n", { count: selected });
    q("#selection-remove-text").textContent = t("ui.data.selection.remove", { count: selected });
    q("#data-project").textContent = t("ui.data.project", { name: project.name });
    q("#drop-project").textContent = t("ui.data.drop.project", { name: project.name });
  }

  /**
   * Disable or enable the import buttons, and show why while an import runs.
   * @param {boolean} busy - true while an import runs.
   */
  function setBusy(busy) {
    for (const button of importButtons) {
      button.disabled = busy;
    }
    q("#data-busy").hidden = !busy;
  }

  /**
   * Show the report card (or remove it).
   * @param {Object|null} report - the report, or null to clear.
   * @param {number} [skipped=0] - files of a dropped folder that were not images.
   */
  function showReport(report, skipped = 0) {
    shownReport = report === null ? null : { report, skipped };
    const holder = q("#data-report");
    if (report === null) {
      holder.replaceChildren();
      return;
    }
    holder.replaceChildren(
      createImportReport(report, {
        skipped,
        onShowNew: () => grid.markNew(Math.max(0, info.total - report.counts.added), true),
        onDismiss: () => {
          if (report.jobId) {
            writeSetting(DISMISSED_KEY, report.jobId);
          }
          showReport(null);
        },
      }),
    );
  }

  /**
   * Follow an import until it ends, then show its report and the new images.
   * @param {{finished: Promise<Object|null>, cancel: Function}} run - the running import.
   * @param {number} [skipped=0] - files of a dropped folder that were not images.
   */
  function follow(run, skipped = 0) {
    session = run;
    setBusy(true);
    showReport(null);
    paint();
    run.finished.then(async (report) => {
      if (report === null) {
        return;  // the person left the page: the import goes on in the app, the page finds it again
      }
      session = null;
      progress.hide();
      setBusy(false);
      showReport(report, skipped);
      if (report.labels?.classes_created.length > 0) {
        await refreshClasses();
      }
      await grid.reload(filter);
      if (report.counts.added > 0 && info.total > report.counts.added) {  // all new = nothing to tell apart
        await grid.markNew(Math.max(0, info.total - report.counts.added), false);
      }
      paint();
    });
  }

  /**
   * Read the classes of the project again (an import with classes may have created some) and show them.
   * @returns {Promise<void>} resolves when the grid and the filters have them.
   */
  async function refreshClasses() {
    try {
      ({ classes } = await api(`/api/projects/${project.id}`, { quiet: true }));
      project.classes = classes;
      grid.setClasses(classes);
      filters.setClasses(classes);
    } catch (error) {
      /* the old classes stay; the next visit of the page reads them again */
    }
  }

  /**
   * Follow an export until it ends; the card shows every state.
   * @param {Object} job - the queued job as the API gave it.
   */
  function startExport(job) {
    showReport(null);
    followExport(job, exportCard, signal);
  }

  /**
   * Open the export dialog.
   * @param {string} [layout] - the layout to start with.
   * @param {string[]} [selected] - the image ids selected in the grid.
   */
  function openExport(layout, selected = []) {
    openExportDialog({ project, layout, selected, onStarted: startExport });
  }

  /**
   * Send files chosen or dropped by the person.
   * @param {File[]} files - the files.
   * @param {number} [skipped=0] - files of a dropped folder that were left out because they are not images.
   */
  function startUpload(files, skipped = 0) {
    if (session !== null) {
      showToast(t("ui.data.busy"), { kind: "error" });
      return;
    }
    if (files.length === 0) {
      showToast(t("ui.data.no_images"), { kind: "error" });
      return;
    }
    follow(uploadFiles(project.id, files, { onChange: progress.update, signal, detectMasks: masksBox.checked }), skipped);
  }

  /**
   * Open the lightbox on an image of the grid.
   * @param {number} index - its position.
   */
  function openAt(index) {
    openLightbox({
      index,
      imageAt: grid.imageAt,
      total: () => grid.state().total,
      loadMore: () => grid.loadMore(),
      onClose: (last) => grid.focusIndex(last),
    });
  }

  /**
   * Ask for the confirmation, then remove the selected images from the project.
   */
  function confirmRemove() {
    const ids = grid.selectedIds();
    const failure = el("p", { class: "field-error", role: "alert" });
    const body = el(
      "div",
      { class: "form" },
      el("p", { text: t("ui.data.remove.body", { count: ids.length, name: project.name }) }),
      el("p", { class: "muted", text: t("ui.data.remove.keep") }),
      failure,
    );

    /**
     * Remove the images.
     * @returns {Promise<boolean|undefined>} false (keeps the dialog open) when the API refused.
     */
    async function remove() {
      failure.textContent = "";
      try {
        const answer = await api(`/api/projects/${project.id}/images`, { method: "DELETE", body: { ids }, quiet: true });
        grid.removeIds(answer.removed);
        window.setTimeout(() => grid.state().loaded > 0 && grid.focusIndex(grid.activeIndex()), 0);  // the button that opened this is gone
        showToast(t("ui.data.remove.done", { count: answer.removed.length }), { kind: "ok" });
        return undefined;
      } catch (error) {
        if (!(error instanceof ApiError)) {
          throw error;
        }
        failure.textContent = errorText(error);
        return false;
      }
    }

    openDialog({
      title: t("ui.data.remove.title", { count: ids.length }),
      body,
      actions: [{ label: t("ui.data.remove.confirm"), kind: "danger", onClick: remove }],
    });
  }

  // ---------- the buttons ----------
  const fileInput = q("#file-input");
  const masksBox = q("#upload-masks");
  masksBox.checked = readSetting(MASKS_KEY, "on") !== "off";
  masksBox.addEventListener("change", () => writeSetting(MASKS_KEY, masksBox.checked ? "on" : "off"), { signal });
  for (const button of importButtons) {
    button.addEventListener("click", () => {
      if (button.dataset.import === "folder") {
        folderDialog(project.id, (job) => follow(trackJob(job, { onChange: progress.update, signal })));
      } else if (button.dataset.import === "labeled") {
        openLabeledImport(project, (job) => follow(trackJob(job, { onChange: progress.update, signal })));
      } else {
        fileInput.click();
      }
    });
  }
  fileInput.addEventListener("change", () => {
    const files = [...fileInput.files];
    fileInput.value = "";
    startUpload(files);
  });

  const filters = createFilterBar({
    projectId: project.id,
    classes,
    onChange: (next) => {
      filter = next;
      paint();
      grid.reload(filter);
    },
  });
  filters.set(filter);
  q("#data-filters").append(filters.element);
  q("#selection-label").addEventListener("click", () => {
    if (classes.length === 0) {
      showToast(t("ui.data.selection.no_classes"), { kind: "error" });
      return;
    }
    startBatchLabel({
      project,
      classes,
      grid,
      onLabeled: (ids, classId) => {
        const stays = filter.kind === "all" || filter.kind === "labeled" || (filter.kind === "class" && filter.classId === classId);
        if (!stays) {
          grid.removeIds(ids);  // they no longer match the filter on screen
        }
      },
    });
  });
  q("#select-all").addEventListener("click", () => grid.selectAll());
  q("#selection-clear").addEventListener("click", () => grid.clearSelection());
  q("#selection-open").addEventListener("click", () => {
    const [id] = grid.selectedIds();
    const index = [...Array(grid.state().loaded).keys()].find((i) => grid.imageAt(i)?.id === id);
    if (index !== undefined) {
      openAt(index);
    }
  });
  q("#selection-remove").addEventListener("click", confirmRemove);
  q("#selection-export").addEventListener("click", () => openExport(undefined, grid.selectedIds()));
  q("#data-actions").append(
    createMenu({
      label: t("ui.export.menu"),
      text: t("ui.export.menu"),
      iconName: "download",
      items: [
        { label: t("ui.export.menu.folders"), icon: "folder", onSelect: () => openExport("folders") },
        { label: t("ui.export.menu.csv"), icon: "tasks", onSelect: () => openExport("csv") },
      ],
    }),
  );

  const size = q("#thumb-size");
  size.value = readSetting(SIZE_KEY, size.value);
  grid.setSize(Number(size.value));
  size.addEventListener("input", () => {
    grid.setSize(Number(size.value));
    writeSetting(SIZE_KEY, size.value);
  });

  // ---------- drag and drop over the whole page ----------
  const overlay = q("#drop-overlay");
  let depth = 0;
  const dropOptions = { signal };
  document.addEventListener(
    "dragenter",
    (event) => {
      if (hasFiles(event.dataTransfer)) {
        event.preventDefault();
        depth += 1;
        overlay.hidden = session !== null;
      }
    },
    dropOptions,
  );
  document.addEventListener(
    "dragover",
    (event) => {
      if (hasFiles(event.dataTransfer)) {
        event.preventDefault();  // without this the browser would open the file instead of dropping it here
        event.dataTransfer.dropEffect = session === null ? "copy" : "none";
      }
    },
    dropOptions,
  );
  document.addEventListener(
    "dragleave",
    () => {
      depth = Math.max(0, depth - 1);
      if (depth === 0) {
        overlay.hidden = true;
      }
    },
    dropOptions,
  );
  document.addEventListener(
    "drop",
    (event) => {
      if (!hasFiles(event.dataTransfer)) {
        return;
      }
      event.preventDefault();
      depth = 0;
      overlay.hidden = true;
      if (document.querySelector("dialog[open]")) {
        return;
      }
      filesFromDrop(event.dataTransfer).then(({ files, skipped }) => startUpload(files, skipped));
    },
    dropOptions,
  );

  // ---------- texts again after a language change ----------
  document.addEventListener(
    "cl:language",
    () => {
      paint();
      filters.refresh();
      progress.refresh();
      exportCard.refresh();
      grid.refresh();
      if (shownReport) {
        showReport(shownReport.report, shownReport.skipped);
      }
    },
    dropOptions,
  );

  paint();
  const firstPage = grid.reload(filter);
  try {
    const { running, last } = await findImports(project.id);
    if (signal.aborted) {
      return;
    }
    if (running) {
      follow(trackJob(running, { onChange: progress.update, signal }));
    } else if (last && last.id !== readSetting(DISMISSED_KEY, "")) {
      showReport(reportFromJob(last));
    }
    const exports = await findExports(project.id);
    if (exports.running) {
      followExport(exports.running, exportCard, signal);
    } else if (exports.last && exports.last.id !== readSetting(DISMISSED_EXPORT_KEY, "")) {
      exportCard.update(exports.last);
    }
  } catch (error) {
    /* without the job list the page still works; a running import is found at the next visit */
  }
  await firstPage;
}
