/**
 * The Data page of one project: the Import and Export menus, the drop zone, the banners (progress, report, export),
 * the two tabs (Tasks and Images) and, in Images, the toolbar with the filters, the selection bar and the grid, tied
 * together. The filters start with the review filter of Label (To label | Suggestions to review | Labeled, with
 * counts, level chips and the held-back toggle), then "By class", "Reference" and the legend of the chips; "Review
 * these in Label" opens the same view in Label.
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
import { sectionHref } from "../shell/current-project.js";
import { ALL, classIdsFromRoute, keepClassesInRoute, requestReview, routeWithClasses, takeRequestedFilter, takeRequestedTask, withClassIds } from "../shell/image-filter.js";
import { readQuery, withQueryKey } from "../shell/routes.js";
import { readSetting, writeSetting } from "../shell/store.js";
import { labelableImages, progressSentence } from "../shell/progress.js";
import { showToast } from "../shell/toast.js";
import { BOX_TYPES, SHAPE_TYPES, loadTypes, offersMasks, typePath } from "../shell/types.js";
import { startBatchLabel } from "./batch-label.js";
import { filesFromDrop, hasFiles } from "./dropped-files.js";
import { createFilterBar } from "./filter-bar.js";
import { folderDialog } from "./folder-dialog.js";
import { createIdsChip, idsFromRoute, idsQuery, routeWithIds } from "./ids-chip.js";
import { createImageSearch, searchQuery } from "./image-search.js";
import { cancelExport, createExportCard, findExports, followExport } from "./export-card.js";
import { openExportDialog } from "./export-dialog.js";
import { createImageGrid, describeImage } from "./image-grid.js";
import { createImportCard } from "./import-card.js";
import { createLearnPanel } from "./learn-panel.js";
import { createImportReport } from "./import-report.js";
import { findImports, reportOfLast, trackJob, uploadFiles } from "./import-session.js";
import { openBoxesImport, openShapesImport } from "./boxes/boxes-dialog.js";
import { openLabeledImport } from "./labeled-dialog.js";
import { openLightbox } from "./lightbox.js";
import { createMenu } from "./menu.js";
import { createShapeOverlay } from "./shape-overlay.js";
import { createProvenanceLegend } from "./provenance-legend.js";
import { emptyList } from "./review-empty.js";
import { createReviewFilter } from "./review-filter.js";
import { createReferenceBar } from "./reference-bar.js";
import { canPromote, startPromote } from "./reference-promote.js";
import { canReserve, startReserveSelected, startReserveShare } from "./reserve-dialog.js";
import { WHOLE, createScopeBar, scopeQuery } from "./scope-bar.js";
import { addFilesDialog } from "./task-dialogs.js";
import { createTaskList } from "./task-list.js";

const SIZE_KEY = "thumb_size";
const SIZES = [6, 8, 12];  // small, medium and large thumbnails (rem)
const TAB_KEY = "data_tab";
const DISMISSED_KEY = "dismissed_import";
const DISMISSED_EXPORT_KEY = "dismissed_export";
/** How long after the page opens the counts of the header are read once more (a save of the page before may land late). */
const COUNTS_RECHECK_MS = 1500;
const SHOW_REFERENCE_KEY = "show_reference";  // off by default: seeing the answers would bias the person

/**
 * Mount the Data page of a project.
 * @param {HTMLElement} root - the page (the cloned `view-data` template).
 * @param {{id: string, name: string, type: string, typeList: Object[], classes: Object[]}} project - the project, with the
 *   annotation type worked on and its classes (see `withTypes`).
 * @param {AbortSignal} signal - aborted when the person leaves the page.
 * @returns {Promise<void>} resolves when the first page of images (or the running import) is shown.
 */
export async function mountLibrary(root, project, signal) {
  const q = (selector) => root.querySelector(selector);
  const importButtons = [...root.querySelectorAll("[data-import]")];
  let classes = project.classes ?? [];
  const asked = takeRequestedFilter(project.id);  // "Show these images" of the class panel
  const segments = new Set(["to_label", "review", "labeled", "status"]);
  const importAsked = readQuery(window.location.hash).import === "labeled";  // Evaluate asks for the import dialog, once
  if (importAsked) {
    window.history.replaceState(null, "", withQueryKey(window.location.hash, "import", ""));
  }
  const reserveAsked = readQuery(window.location.hash).reserve === "1";  // a "Keep some" link of Models or Evaluate, once
  if (reserveAsked) {
    window.history.replaceState(null, "", withQueryKey(window.location.hash, "reserve", ""));
  }
  const routed = classIdsFromRoute(window.location.hash, classes);  // `?class=c001,c004`: the view of a link or a reload
  const fromRoute = routed.length > 0 ? { kind: "class", classIds: routed } : ALL;
  let filter = asked !== null && (segments.has(asked.kind) || asked.classIds.some((id) => classes.some((item) => item.id === id))) ? asked : fromRoute;
  keepClassesInRoute(filter, classes);
  let review = null;
  let referenceBar = null;  // the line about the images kept to measure, once it is made
  let filterBar = null;  // the filter bar, once it is made (the grid can report before)
  let currentModel = null;  // the number of the model the suggestions come from, null while there is none
  let scope = WHOLE;
  let ids = idsFromRoute(window.location.hash);  // `?ids=i001,i002`: the images of a link (the version card of an anomaly model)
  let nameText = "";  // what the file name search applies ("" is no search)
  let tab = readSetting(TAB_KEY, "images") === "tasks" ? "tasks" : "images";
  let projectImages = 0;  // images of the project (kept while no filter or scope narrows the list)
  let showReference = readSetting(SHOW_REFERENCE_KEY, "off") === "on";
  let tasks = [];
  let tasksKnown = false;  // the tasks have been fetched (before that the header would say "0 tasks")
  let session = null;
  let info = { total: 0, loaded: 0, selected: 0, hasMore: false, loading: true, failed: false };
  let shownReport = null;
  // an import report stays until the person leaves the page (a reload keeps it); it is not there again at the next visit
  signal.addEventListener("abort", () => {
    if (shownReport?.report.jobId) {
      writeSetting(DISMISSED_KEY, shownReport.report.jobId);
    }
  }, { once: true });
  let settled = false;  // the first answer of the grid has arrived

  const progress = createImportCard({ onCancel: () => session?.cancel().catch(() => showToast(t("ui.error.network"), { kind: "error" })) });
  q("#data-progress").append(progress.element);
  const grid = createImageGrid({
    projectId: project.id,
    scope: { type: project.type, ...referenceQuery() },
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
  const scopeBar = createScopeBar({
    projectId: project.id,
    type: project.type,
    onChange: (next) => showScope(next, false, false),
  });
  q("#data-scope").append(scopeBar.element);
  const imageSearch = createImageSearch({
    onChange: (text) => {
      nameText = text;
      paint();
      grid.setScope(gridScope(scope));
    },
  });
  q("#data-search").append(imageSearch.element);
  const idsChip = createIdsChip({ onClear: () => setIds([]) });
  idsChip.set(ids);
  q("#data-ids").append(idsChip.element);
  const taskPanel = createTaskList({
    project,
    signal,
    onShow: (task, job) => showScope({ task: task.id, job }, true),
    onExport: (task) => openExport(undefined, [], task),
    onChanged: () => grid.reload(filter),
    onTasks: (next) => {
      tasks = next;
      tasksKnown = true;
      if (scopeBar.setTasks(next)) {
        showScope(WHOLE, false);  // the task of the grid is gone (deleted)
      }
      paint();
    },
  });
  q("#data-tasks").append(taskPanel.element);

  /**
   * Give the query parameter that asks the server for the class of the reference labels, only when the person
   * switched them on.
   * @returns {Object<string, string>} `{show_reference: "true"}` or nothing.
   */
  function referenceQuery() {
    return showReference ? { show_reference: "true" } : {};
  }

  /**
   * Give the query parameters the grid asks the server with: the type, the task and job, the reference toggle and
   * the file name search.
   * @param {{task: number|null, job: number|null}} part - the task and job to show.
   * @returns {Object<string, string>} the parameters.
   */
  function gridScope(part) {
    return { type: project.type, ...scopeQuery(part), ...referenceQuery(), ...searchQuery(nameText), ...idsQuery(ids) };
  }

  /**
   * Cut the list to some image ids (or to all the images again with none), keep them in the address and ask the grid.
   * @param {string[]} next - the ids.
   */
  function setIds(next) {
    ids = next;
    window.history.replaceState(null, "", routeWithIds(window.location.hash, ids));
    idsChip.set(ids);
    paint();
    grid.setScope(gridScope(scope));
  }

  /**
   * Write the texts that depend on the state: the count, the selection bar and which blocks are visible.
   */
  function paint() {
    const { total, loaded, selected, loading, failed } = info;
    settled = settled || !loading;
    const searching = nameText !== "";
    const narrowed = filter.kind !== "all" || scope.task !== null || searching || ids.length > 0;
    const active = (filter.kind !== "all" ? 1 : 0) + (scope.task !== null ? 1 : 0) + (searching ? 1 : 0) + (ids.length > 0 ? 1 : 0);
    referenceBar?.setActive(filter.kind === "reference");
    q("#filters-count").textContent = active > 0 ? ` (${active})` : "";  // how many filters narrow the list, on the button that hides them
    if (!narrowed && !loading) {
      projectImages = total;
    }
    const bare = total === 0 && !narrowed && !failed && !loading;  // nothing to list (yet): no library, no filters (the toolbar stays while a list is read again)
    const empty = settled && bare && session === null && !loading;
    q("#data-loading").hidden = settled;
    q("#data-empty").hidden = !empty;
    q("#data-tabs").hidden = !settled || bare;
    q("#data-library").hidden = !settled || bare || tab !== "images";
    q("#data-tasks").hidden = !settled || bare || tab !== "tasks";
    q("#data-actions").hidden = !settled || empty;
    for (const button of root.querySelectorAll("[data-tab]")) {
      const chosen = button.dataset.tab === tab;
      button.setAttribute("aria-selected", String(chosen));
      button.tabIndex = chosen ? 0 : -1;
    }
    const importing = session !== null;  // the task and the labels are registered when the import ends: no lagging numbers
    q("#data-tab-tasks-count").textContent = importing ? "" : formatNumber(tasks.length);
    q("#data-tab-images-count").textContent = importing ? "" : formatNumber(projectImages);
    q("#library-nomatch").hidden = !(total === 0 && narrowed && !loading);
    if (!q("#library-nomatch").hidden) {
      paintNoMatch();
    }
    q("#library-count").textContent =
      total === 0 ? t("ui.data.count", { count: 0 }) : t("ui.data.showing", { shown: loaded, count: total });
    if (!loading) {
      filterBar?.announce(total);
    }
    const allShown = loaded > 0 && selected === loaded;
    const selectAll = q("#select-all");
    selectAll.textContent = t("ui.data.selection.select_all", { count: formatNumber(loaded) });
    selectAll.title = t("ui.data.select_hint");
    selectAll.disabled = loaded === 0 || allShown;
    q("#selection-count").textContent = selected > 0 ? t("ui.data.selection.count", { count: selected }) : "";
    q("#selection-bar").hidden = selected === 0;
    q("#selection-open").hidden = selected !== 1;
    q("#selection-clear").hidden = selected === 0;
    q("#selection-remove").hidden = selected === 0;
    q("#selection-export").hidden = selected === 0;
    q("#selection-export-text").textContent = t("ui.export.selection", { count: selected });
    q("#selection-label").hidden = selected === 0 || SHAPE_TYPES.has(project.type);  // regions are labelled in Label, with no class for the whole image
    q("#selection-label-text").textContent = t("ui.data.selection.label_n", { count: selected });
    const promotable = grid.selectedImages().filter(canPromote).length;
    const reservable = grid.selectedImages().filter(canReserve).length;
    q("#selection-reserve").hidden = reservable === 0;
    q("#selection-reserve-text").textContent = t("ui.reference.reserve.selection", { count: reservable, images: formatNumber(reservable) });
    q("#selection-promote").hidden = promotable === 0;
    q("#selection-promote-text").textContent = t("ui.reference.promote.button", { count: promotable, images: formatNumber(promotable) });
    q("#selection-remove-text").textContent = t("ui.data.selection.remove", { count: selected });
    const labeledTotal = tasks.reduce((sum, task) => sum + task.labeled, 0);
    q("#data-project").textContent = importing ? t("ui.data.context.importing") : !settled || !tasksKnown ? "" : t("ui.data.context", {
      images: t("ui.data.count.images", { count: projectImages, number: formatNumber(projectImages) }),
      tasks: t("ui.data.count.tasks", { count: tasks.length, number: formatNumber(tasks.length) }),
      progress: progressSentence(labeledTotal, labelableImages(projectImages, tasks.reduce((sum, task) => sum + (task.references ?? 0), 0))),
    });
    q("#drop-project").textContent = t("ui.data.drop.project", { name: project.name });
    paintTypeHint();
  }

  /**
   * Say which annotation type the import and export of this page are for, when the project has more than one:
   * they follow the type chosen in the switcher at the top.
   */
  function paintTypeHint() {
    const hint = q("#data-type-hint");
    const others = (project.typeList ?? []).filter((item) => item.id !== project.type);
    hint.hidden = others.length === 0;
    if (others.length > 0) {
      hint.textContent = t("ui.data.type_hint", { type: t(`ui.type.${project.type}.chip`), others: others.map((item) => t(`ui.type.${item.id}.chip`)).join(", ") });
    }
  }

  /**
   * Disable or enable the import buttons, and show why while an import runs.
   * @param {boolean} busy - true while an import runs.
   */
  function setBusy(busy) {
    for (const button of [...importButtons, ...root.querySelectorAll("[data-add-menu] .menu > button, [data-import-menu] .menu > button")]) {
      button.disabled = busy;
    }
    q("#data-busy").hidden = !busy;
  }

  /**
   * Show the report card (or remove it).
   * @param {Object|null} report - the report, or null to clear.
   * @param {number} [skipped=0] - files of a dropped folder that were not images.
   * @param {boolean} [collapsed=false] - keep its details closed (a newer result is on screen).
   */
  function showReport(report, skipped = 0, collapsed = false) {
    shownReport = report === null ? null : { report, skipped, collapsed };
    const holder = q("#data-report");
    if (report === null) {
      holder.replaceChildren();
      return;
    }
    holder.replaceChildren(
      createImportReport(report, {
        skipped,
        collapsed,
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
      await taskPanel.reload();
      await grid.reload(filter);
      referenceBar.reload();
      readReview();  // the segments count the images just added
      learn.refresh();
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
      const types = await loadTypes(project.id);
      classes = types.find((item) => item.id === project.type)?.classes ?? classes;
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
   * @param {Object|null} [task] - export only this task (as the API gave it).
   */
  function openExport(layout, selected = [], task = null) {
    openExportDialog({ project, layout, selected, task, onStarted: startExport });
  }

  /**
   * Choose the tab to show (Tasks or Images) and remember it.
   * @param {string} next - "tasks" or "images".
   */
  function showTab(next) {
    tab = next;
    writeSetting(TAB_KEY, next);
    paint();
  }

  /**
   * Show the images of the whole project, of a task or of one job in the grid, with the selects and the Tasks panel
   * agreeing.
   * @param {{task: number|null, job: number|null}} next - the scope.
   * @param {boolean} reveal - bring the grid into view (a "Show images" button was pressed).
   * @param {boolean} [setSelects=true] - write the scope in the selects too (false when they are the source).
   */
  function showScope(next, reveal, setSelects = true) {
    scope = next;
    taskPanel.setViewing(next);
    paint();
    if (setSelects) {
      scopeBar.set(next);
    }
    grid.setScope(gridScope(next));
    readReview();
    if (reveal) {
      showTab("images");  // "Show images" of a task or job: the grid is in the Images tab
    }
  }

  /**
   * Ask the name of the task and the images per job for files chosen or dropped by the person, then send them.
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
    addFilesDialog({
      projectId: project.id,
      tasks,
      count: files.length,
      masks: offersMasks(project),
      onStart: ({ task_name: taskName, job_size: jobSize, detect_masks: detectMasks }) => {
        const options = { onChange: progress.update, signal, detectMasks, taskName: taskName ?? null, jobSize };
        follow(uploadFiles(project.id, files, options), skipped);
      },
    });
  }

  /**
   * Give the text of the import of labelled images for the annotation type of the project.
   * @returns {string} the key: images with boxes, with polygons and masks, or with classes.
   */
  function labeledEntry() {
    return BOX_TYPES.has(project.type) ? "ui.boximport.entry" : SHAPE_TYPES.has(project.type) ? "ui.shapeimport.entry" : "ui.labeled.entry";
  }

  /**
   * Start one of the ways to add images (the buttons and the phone menu both end here).
   * @param {string} kind - "files", "folder" or "labeled".
   */
  function startImport(kind) {
    const started = (job) => follow(trackJob(job, { onChange: progress.update, signal }));
    if (kind === "folder") {
      folderDialog(project.id, tasks, started, offersMasks(project));
    } else if (kind === "labeled") {
      (BOX_TYPES.has(project.type) ? openBoxesImport : SHAPE_TYPES.has(project.type) ? openShapesImport : openLabeledImport)(project, started, null, tasks);
    } else {
      fileInput.click();
    }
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
      describe: (image) => describeImage(image, new Map(classes.map((item) => [item.id, item])), SHAPE_TYPES.has(project.type)),
      shapes: SHAPE_TYPES.has(project.type) ? createShapeOverlay({ projectId: project.id, type: project.type, colorOf: (id) => classes.find((item) => item.id === id)?.color ?? "" }) : null,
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
        taskPanel.reload();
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
  for (const button of importButtons) {
    button.addEventListener("click", () => startImport(button.dataset.import));
    const caption = button.dataset.import === "labeled" && labeledEntry() !== "ui.labeled.entry" ? button.querySelector("[data-i18n]") : null;
    if (caption) {
      caption.dataset.i18n = labeledEntry(); // a project of boxes imports images with boxes, one of segmentation with regions
      caption.textContent = t(labeledEntry());
    }
  }

  /**
   * Read everything again after images were kept to measure (or given back to teaching).
   */
  function afterReserve() {
    grid.reload(filter);
    referenceBar.reload();
    taskPanel.reload();
    learn.refresh();
    readReview();
  }

  /**
   * Open the dialog that keeps a share of the labelled images to measure.
   */
  function reserveShare() {
    startReserveShare({ project, onDone: afterReserve });
  }

  /**
   * Build the menus again, in the current language: Import (files, folder, labeled dataset) in the page header,
   * "Add images" in the empty state on a phone, and Export.
   */
  function paintMenus() {
    const items = [
      { label: t("ui.data.choose_files"), icon: "upload", onSelect: () => startImport("files") },
      { label: t("ui.data.import_folder"), icon: "folder", onSelect: () => startImport("folder") },
      { label: t(labeledEntry()), icon: "tag", onSelect: () => startImport("labeled") },
    ];
    for (const holder of root.querySelectorAll("[data-import-menu]")) {
      holder.replaceChildren(createMenu({ label: t("ui.data.import"), text: t("ui.data.import"), iconName: "upload", variant: "primary", size: "md", items }));
    }
    for (const holder of root.querySelectorAll("[data-add-menu]")) {
      holder.replaceChildren(createMenu({ label: t("ui.data.add"), text: t("ui.data.add"), iconName: "plus", variant: "primary", items }));
    }
    for (const holder of root.querySelectorAll("[data-export-menu]")) {
      holder.replaceChildren(
        createMenu({
          label: t("ui.export.menu"),
          text: t("ui.export.menu"),
          iconName: "download",
          size: "md",
          items: BOX_TYPES.has(project.type) || SHAPE_TYPES.has(project.type)
            ? [
                { label: t("ui.export.menu.coco"), icon: "download", onSelect: () => openExport("coco") },
                { label: t("ui.export.menu.yolo"), icon: "download", onSelect: () => openExport("yolo") },
                { label: t("ui.export.menu.cvat"), icon: "download", onSelect: () => openExport("cvat") },
                ...(SHAPE_TYPES.has(project.type)
                  ? [
                      { label: t("ui.export.menu.masks"), icon: "download", onSelect: () => openExport("masks") },
                      { label: t("ui.export.menu.mask_classes"), icon: "download", onSelect: () => openExport("mask_classes") },
                    ]
                  : []),
              ]
            : [
                { label: t("ui.export.menu.folders"), icon: "download", onSelect: () => openExport("folders") },
                { label: t("ui.export.menu.csv"), icon: "download", onSelect: () => openExport("csv") },
              ],
        }),
      );
    }
    for (const button of root.querySelectorAll("[data-add-menu] .menu > button, [data-import-menu] .menu > button")) {
      button.disabled = session !== null;
    }
  }
  paintMenus();
  fileInput.addEventListener("change", () => {
    const files = [...fileInput.files];
    fileInput.value = "";
    startUpload(files);
  });

  referenceBar = createReferenceBar({
    projectId: project.id,
    type: project.type,
    show: showReference,
    onToggle: (on) => {
      showReference = on;
      writeSetting(SHOW_REFERENCE_KEY, on ? "on" : "off");
      grid.setScope(gridScope(scope));
    },
    onReserve: () => reserveShare(),
    onCount: (kept) => filterBar?.setReferenceCount(kept),
  });
  q("#data-reference").append(referenceBar.element);
  referenceBar.reload();
  const filters = createFilterBar({
    projectId: project.id,
    type: project.type,
    classes,
    reference: true,
    kinds: false,
    onChange: (next) => {
      filter = next;
      keepClassesInRoute(filter, classes);
      if (!segments.has(filter.kind) && filter.kind !== "status") {
        reviewFilter.set({ segment: null, level: null });
      }
      paint();
      grid.reload(filter);
      readReview();  // the counts of the segments are of the classes chosen
    },
  });
  filters.set(filter);
  filterBar = filters;
  const reviewFilter = createReviewFilter({
    boxes: BOX_TYPES.has(project.type),
    onLearn: () => learn.button.querySelector("button")?.focus(),
    onChange: applyReview,
    onEverything: () => {
      filter = ALL;
      reviewFilter.set({ segment: null, level: null });
      filters.set(filter);
      paint();
      grid.reload(filter);
    },
  });
  reviewFilter.set({ segment: segments.has(filter.kind) ? filter.kind : null, level: filter.level ?? null, includeReference: Boolean(filter.includeReference) });
  const legend = createProvenanceLegend({ folded: true });
  const inLabel = el("button", {
    type: "button",
    class: "btn btn-secondary btn-sm review-in-label",
    onclick: () => {
      const state = reviewFilter.state();
      requestReview(project.id, { segment: state.segment ?? "review", level: state.level, includeReference: state.includeReference });
      window.location.hash = routeWithClasses(sectionHref("label", scope.task, scope.job), filter.classIds ?? [], classes);  // the classes go with the link
    },
  });
  q("#data-filters").append(reviewFilter.element);
  q("#data-in-label").append(inLabel);
  q("#data-class-filters").append(el("div", { class: "data-filter-row" }, filters.element, legend.element));

  /**
   * Show a state of the review filter: the grid is read again with it.
   * @param {Object} state - the `ReviewState` (segment, level, includeReference).
   */
  function applyReview(state) {
    const classIds = filter.classIds ?? [];  // the classes stay: they work inside the segment
    if (state.segment === "labeled" && state.status) {
      filter = { kind: "status", classIds, status: [state.status] };  // a type of boxes: one state of the labeled images
    } else {
      filter = state.segment === null ? withClassIds(ALL, classIds) : { kind: state.segment, classIds, level: state.level, includeReference: state.includeReference };
    }
    keepClassesInRoute(filter, classes);
    filters.set(filter);
    paint();
    grid.reload(filter);
    readReview();
  }

  /**
   * Take the classes out of the filter ("Show all classes" of an empty list); the segment stays.
   */
  function showAllClasses() {
    filter = withClassIds(filter, []);
    keepClassesInRoute(filter, classes);
    filters.set(filter);
    paint();
    grid.reload(filter);
    readReview();
  }

  /**
   * Say why the grid is empty, with the one button that helps (the sentence and the button come from `emptyList`).
   */
  function paintNoMatch() {
    if (nameText !== "") {  // a name that nothing has: the one way out is to clear it
      q("#library-nomatch-text").textContent = t("ui.data.search_empty", { query: nameText });
      const clear = q("#library-nomatch-action");
      clear.textContent = t("ui.data.search_clear");
      clear.onclick = () => {
        imageSearch.clear();
        q("#data-search-input").focus();
      };
      return;
    }
    if (ids.length > 0) {  // the images of a link are not in this list: the way out is to clear that filter
      q("#library-nomatch-text").textContent = t("ui.data.ids.empty");
      const clear = q("#library-nomatch-action");
      clear.textContent = t("ui.data.ids.clear");
      clear.onclick = () => setIds([]);
      return;
    }
    const classNames = (filter.classIds ?? []).map((id) => classes.find((item) => item.id === id)?.name).filter(Boolean);
    const empty = emptyList({ kind: filter.kind, hasModel: currentModel !== null, level: filter.level ?? null, includeHeld: Boolean(filter.includeReference), review, waiting: (review?.to_label ?? 0) + (review?.to_review ?? 0), classNames, status: filter.status?.[0] ?? null });
    q("#library-nomatch-text").textContent = empty.text;
    const button = q("#library-nomatch-action");
    button.textContent = empty.label;
    button.onclick = () => {
      if (empty.next === null) {
        learn.button.querySelector("button")?.focus();
        return;
      }
      if (empty.next.classes) {
        showAllClasses();
        return;
      }
      reviewFilter.set(empty.next);
      applyReview(reviewFilter.state());
    };
  }

  /**
   * Read the three buckets of the scope and the suggestions per level, and show them on the review filter.
   * @returns {Promise<void>} resolves when they are shown (the numbers stay when they cannot be read).
   */
  async function readReview() {
    const query = new URLSearchParams(scopeQuery(scope));
    for (const id of filter.classIds ?? []) {
      query.append("class_id", id);
    }
    try {
      const data = await api(`${typePath(project.id, project.type)}/labels/summary?${query}`, { quiet: true });
      review = data.suggestions ? { ...data.suggestions, status: data.status ?? null } : null;
      reviewFilter.setCounts(review, currentModel);
    } catch (error) {
      /* the numbers on screen stay */
    }
  }

  const learn = createLearnPanel({
    projectId: project.id,
    type: project.type,
    signal,
    toTrain: BOX_TYPES.has(project.type),  // boxes learn in Models > Train
    fold: true,  // one line "Model m7, 55 examples. Details": the second sentence is behind the disclosure
    onLearned: () => {
      grid.reload(filter);
      readReview();
    },
    onState: (data) => {
      currentModel = data.current ?? data.models[0]?.number ?? null;
      reviewFilter.setModel(data.models.length > 0);
      reviewFilter.setCounts(review, currentModel);
    },
  });
  q("#data-learn").append(learn.button);
  q("#data-learn-card").append(learn.card);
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
        taskPanel.reload();
        const inClasses = (filter.classIds ?? []).length === 0 || filter.classIds.includes(classId);
        const stays = inClasses && (filter.kind === "all" || filter.kind === "labeled" || filter.kind === "class");
        if (!stays) {
          grid.removeIds(ids);  // they no longer match the filter on screen: a validated image leaves at once
        }
        readReview();
        referenceBar.reload();  // a labelled reference image leaves the evaluation
        learn.refresh();
      },
    });
  });
  q("#selection-reserve").addEventListener("click", () => startReserveSelected({ project, images: grid.selectedImages(), onDone: afterReserve }));
  q("#selection-promote").addEventListener("click", () =>
    startPromote({
      project,
      images: grid.selectedImages(),
      onDone: () => {
        grid.reload(filter);
        referenceBar.reload();
        taskPanel.reload();
        learn.refresh();
      },
    }),
  );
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
  const sizeButtons = [...q("#thumb-size").querySelectorAll("button")];

  /**
   * Show which thumbnail size is chosen and give it to the grid.
   * @param {number} value - one of `SIZES`.
   */
  function setSize(value) {
    grid.setSize(value);
    for (const button of sizeButtons) {
      button.setAttribute("aria-pressed", String(Number(button.dataset.size) === value));
    }
  }
  const saved = Number(readSetting(SIZE_KEY, "8"));
  setSize(SIZES.reduce((best, value) => (Math.abs(value - saved) < Math.abs(best - saved) ? value : best)));
  for (const button of sizeButtons) {
    button.addEventListener("click", () => {
      writeSetting(SIZE_KEY, button.dataset.size);
      setSize(Number(button.dataset.size));
    }, { signal });
  }
  for (const button of root.querySelectorAll("[data-tab]")) {
    button.addEventListener("click", () => showTab(button.dataset.tab), { signal });
  }
  q("#filters-toggle").addEventListener(
    "click",
    (event) => {
      const bar = q(".library-bar");
      const open = !bar.hasAttribute("data-open");
      bar.toggleAttribute("data-open", open);
      event.currentTarget.setAttribute("aria-expanded", String(open));
    },
    { signal },
  );
  q("#data-tabs").addEventListener(
    "keydown",
    (event) => {
      const order = [...root.querySelectorAll("[data-tab]")];
      const at = order.findIndex((button) => button.dataset.tab === tab);
      const move = { ArrowRight: 1, ArrowLeft: -1 }[event.key];
      if (move !== undefined) {
        event.preventDefault();
        const next = order[(at + move + order.length) % order.length];
        showTab(next.dataset.tab);
        next.focus();
      }
    },
    { signal },
  );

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
      paintMenus();
      taskPanel.refresh();
      scopeBar.refresh();
      imageSearch.refresh();
      idsChip.refresh();
      filters.refresh();
      reviewFilter.refresh();
      legend.refresh();
      inLabel.textContent = t("ui.review.in_label");
      learn.refreshTexts();
      referenceBar.refresh();
      progress.refresh();
      exportCard.refresh();
      grid.refresh();
      if (shownReport) {
        showReport(shownReport.report, shownReport.skipped, shownReport.collapsed);
      }
    },
    dropOptions,
  );

  const wanted = takeRequestedTask(project.id);
  if (wanted !== null) {
    scope = { task: wanted, job: null };
    tab = "images";
    taskPanel.setViewing(scope);
    scopeBar.set(scope);
    grid.setScope(gridScope(scope));
  }
  inLabel.textContent = t("ui.review.in_label");
  window.addEventListener("focus", () => readReview(), dropOptions);  // another tab may have reviewed
  readReview();
  paint();
  const firstPage = scope.task === null ? grid.reload(filter) : Promise.resolve();
  taskPanel.reload();
  try {
    const { running, last, finished } = await findImports(project.id);
    if (signal.aborted) {
      return;
    }
    if (running) {
      follow(trackJob(running, { onChange: progress.update, signal }));
    } else if (last && last.id !== readSetting(DISMISSED_KEY, "")) {
      showReport(reportOfLast(last, finished));
    }
    const exports = await findExports(project.id);
    if (exports.running) {
      followExport(exports.running, exportCard, signal);
    } else if (exports.last && exports.last.id !== readSetting(DISMISSED_EXPORT_KEY, "")) {
      exportCard.update(exports.last);
      if (shownReport && (exports.last.finished ?? "") > (shownReport.report.finished ?? "")) {  // only the newest result is open
        showReport(shownReport.report, shownReport.skipped, true);
      }
    }
  } catch (error) {
    /* without the job list the page still works; a running import is found at the next visit */
  }
  if (importAsked && session === null) {
    startImport("labeled");
  }
  if (reserveAsked) {
    reserveShare();
  }
  await firstPage;
  // a page that was just left (the Label workspace) may still be saving: read the counts once more
  setTimeout(() => (signal.aborted ? undefined : taskPanel.reload()), COUNTS_RECHECK_MS);
}
