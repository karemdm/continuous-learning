/**
 * Builds the widgets of the Data page and puts them in the holes of the template: the import card, the grid, the
 * export card, the scope selects, the one search field (file name or content), the ids chip, the Tasks panel, the filters
 * and the Learn panel.
 * @module components/data/data-build
 */

import { t } from "../../shell/i18n.js";
import { el } from "../../shell/dom.js";
import { projectJobs } from "../../shell/poll.js";
import { showToast } from "../../shell/toast.js";
import { BOX_TYPES, SHAPE_TYPES, isObjectType } from "../../shell/types.js";
import { createFilterBar } from "../filter-bar.js";
import { createIdsChip, curationFromRoute, idsQuery } from "../ids-chip.js";
import { createImageSearch, searchQuery } from "../image-search.js";
import { createTextSearch } from "../text-search.js";
import { createExportCard } from "../export-card.js";
import { createImageGrid } from "../image-grid.js";
import { createOutlines } from "../grid/grid-outlines.js";
import { createImportCard } from "../import-card.js";
import { createLearnPanel } from "../learn-panel.js";
import { createProvenanceLegend } from "../provenance-legend.js";
import { createReferenceBar } from "../reference-bar.js";
import { createReviewFilter } from "../review/review-filter.js";
import { createScopeBar } from "../scope-bar.js";
import { wordsFor } from "../shapes/shape-words.js";
import { createTaskList } from "../task-list.js";
import { createCuration } from "../curation/curation.js";
import { createDataSearch } from "./data-search.js";
import { cancelExportJob, dismissExport, openExport } from "./data-menus.js";
import { onGridChange, paint } from "./data-paint.js";
import { closeImportReport } from "./data-import.js";
import { applyReview, onEverything, onFilterChange, onLearned, onModelState, openInLabel, openLearn, refreshData, reserveShare } from "./data-review.js";
import { onReferenceToggle, onSearch, onTasks, readJobsOnce, readRegionIds, setIds, showScope } from "./data-scope.js";
import { markQuery } from "../image-flags.js";
import { markDecorate } from "./data-flags.js";
import { openAt } from "./data-selection.js";
import { FILTER_SEGMENTS, orderQuery, referenceQuery } from "./data-state.js";

/**
 * Draw the tags, the flag and the outlines of a tile of the grid.
 * @param {Object} s - the state of the page.
 * @param {HTMLElement} cell - the tile.
 * @param {Object} image - its image.
 */
function decorateTile(s, cell, image) {
  markDecorate(cell, image);
  s.outlines?.decorate(cell, image);
}

/**
 * Build the import card, the grid, the export card, the scope selects, the one search field (file name, or text whose
 * ranked ids are the ids filter, best first), the ids chip and the Tasks panel.
 * @param {Object} s - the state of the page.
 */
export function buildTop(s) {
  const { project, signal, q } = s;
  s.progress = createImportCard({ onCancel: () => s.session?.cancel().catch(() => showToast(t("ui.error.network"), { kind: "error" })) });
  q("#data-progress").append(s.progress.element);
  s.grid = createImageGrid({
    projectId: project.id,
    scope: { type: project.type, ...searchQuery(s.nameText), ...orderQuery(s.order), ...referenceQuery(s), ...markQuery(s.marks), ...idsQuery(s.ids, s.region) },  // a count of Overview may ask for a mark; a link of Evaluate or a version card for ids; the address an order
    classes: s.classes,
    signal,
    onChange: (next) => onGridChange(s, next),
    decorate: (cell, image) => decorateTile(s, cell, image),
    onOpen: (index) => openAt(s, index),
  });
  q("#data-grid").append(s.grid.element);
  q("#select-all").after(s.grid.jump);  // in the bar beside Select all, not on a row of its own above the grid
  s.outlines = createOutlines({ projectId: project.id, type: project.type, classes: s.classes, grid: s.grid.element });
  if (s.outlines.button) {
    q("#thumb-size").before(s.outlines.button);
  }
  s.exportCard = createExportCard({ onCancel: (jobId) => cancelExportJob(s, jobId), onDismiss: (jobId) => dismissExport(s, jobId) });
  q("#data-export").append(s.exportCard.element);
  s.scopeBar = createScopeBar({
    projectId: project.id,
    type: project.type,
    onChange: (next) => showScope(s, next, false, false),
    onJobs: () => paint(s),  // the chip of the job writes its range as the select does
    readJobs: (task) => readJobsOnce(s, task),
  });
  q("#data-scope").append(s.scopeBar.element);
  s.imageSearch = createImageSearch({ onChange: (text) => onSearch(s, text) });
  s.textSearch = createTextSearch({
    projectId: project.id,
    idPrefix: "data-text",
    signal,
    onResults: (ids, query) => setIds(s, ids, query),
    onClear: () => setIds(s, []),
    onOptions: (options, chosen) => s.search?.onOptions(options, chosen),  // the backbones are entries of the menu of the field
  });
  s.search = createDataSearch({ projectId: project.id, imageSearch: s.imageSearch, textSearch: s.textSearch });
  q("#data-search").append(s.search.element);
  if (s.nameText !== "") {  // the address kept a search: its box shows it
    s.imageSearch.set(s.nameText);
    s.search.showName();
  }
  q("#data-text-status").append(s.textSearch.status);
  s.idsChip = createIdsChip({ onClear: () => setIds(s, []) });
  s.idsChip.set(s.ids, s.idsText, curationFromRoute(window.location.hash) ? { name: null } : null);  // a Curation selection, not a link
  q("#data-ids").append(s.idsChip.element);
  if (s.region !== "") {
    readRegionIds(s);
  }
  s.taskPanel = createTaskList({
    project,
    signal,
    onShow: (task, job) => showScope(s, { task: task.id, job }, true),
    onExport: (task) => openExport(s, undefined, [], task),
    onChanged: () => refreshData(s),
    onTasks: (next) => onTasks(s, next),
    readJobs: (task) => readJobsOnce(s, task),
  });
  q("#data-tasks").append(s.taskPanel.element);
  s.curation = createCuration({ project, classes: s.classes, getTasks: () => s.tasks, getTotal: () => s.projectImages, onChanged: () => refreshData(s), signal });
  q("#data-curation").append(s.curation.element);
}

/**
 * Build the line about the images kept to measure, the filter bar, the review filter, the legend and the link that
 * opens the same view in Label.
 * @param {Object} s - the state of the page.
 */
export function buildFilters(s) {
  const { project, q } = s;
  s.referenceBar = createReferenceBar({
    projectId: project.id,
    type: project.type,
    show: s.showReference,
    onToggle: (on) => onReferenceToggle(s, on),
    onReserve: () => reserveShare(s),
    onCount: (kept) => s.filters?.setReferenceCount(kept),
  });
  q("#data-reference").append(s.referenceBar.element);
  s.referenceBar.reload();
  s.filters = createFilterBar({
    projectId: project.id,
    type: project.type,
    classes: s.classes,
    reference: true,
    kinds: false,
    onChange: (next) => onFilterChange(s, next),
  });
  s.filters.set(s.filter);
  s.reviewFilter = createReviewFilter({
    boxes: BOX_TYPES.has(project.type),
    words: wordsFor(SHAPE_TYPES.has(project.type)),
    onLearn: isObjectType(project.type) ? () => openLearn(s) : null,  // classes have their Learn button
    onChange: (state) => applyReview(s, state),
    onEverything: () => onEverything(s),
  });
  s.reviewFilter.set({ segment: FILTER_SEGMENTS.has(s.filter.kind) ? s.filter.kind : null, level: s.filter.level ?? null, includeReference: Boolean(s.filter.includeReference) });
  s.legend = createProvenanceLegend({ folded: true });
  s.inLabel = el("button", { type: "button", class: "btn btn-secondary btn-sm review-in-label", onclick: () => openInLabel(s) });
  q("#data-filters").append(s.reviewFilter.element);
  q("#data-in-label").append(s.inLabel);
  q("#data-class-filters").append(el("div", { class: "data-filter-row" }, s.filters.element, s.legend.element));
}

/**
 * Build the Learn panel (the button in the toolbar and the card under it). Boxes, polygons and masks have no Learn
 * button in Data: theirs only opens Models > Train, which Label and Overview already offer; classes keep it, since
 * Data labels them in batch.
 * @param {Object} s - the state of the page.
 */
export function buildLearn(s) {
  const { project, q } = s;
  s.jobs = projectJobs(project.id);  // the panel and the import and export cards look in one read of the list
  s.learn = createLearnPanel({
    jobs: s.jobs,
    projectId: project.id,
    type: project.type,
    multiLabel: project.multi_label === true,
    signal: s.signal,
    toTrain: isObjectType(project.type),  // boxes, polygons and masks learn in Models > Train
    fold: true,  // one line "Version m7, learned from 55 examples. Details": the second sentence is behind the disclosure
    openFold: false,  // closed until the person opens it, so the images start high
    onLearned: () => onLearned(s),
    onState: (data) => onModelState(s, data),
    onStarted: () => closeImportReport(s),
    onBusy: (busy) => s.reviewFilter?.setLearning(busy),
    onPaused: (paused) => s.reviewFilter?.setPaused(paused),
  });
  if (!isObjectType(project.type)) {
    q("#data-learn").append(s.learn.button);
  }
  q("#data-learn-card").append(s.learn.card);
}
