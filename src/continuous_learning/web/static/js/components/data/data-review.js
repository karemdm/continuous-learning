/**
 * The review side of the Data page: the review filter of Label (To label, Suggestions to review, Labeled) and its
 * counts, the class filter that works inside it, the Learn panel and the "Review these in Label" link.
 * @module components/data/data-review
 */

import { sectionHref } from "../../shell/current-project.js";
import { ALL, keepClassesInRoute, keepSegmentInRoute, requestReview, routeWithClasses, withClassIds } from "../../shell/image-filter.js";
import { api } from "../../shell/api.js";
import { BOX_TYPES, isObjectType, typePath } from "../../shell/types.js";
import { routeWithIds } from "../ids-chip.js";
import { marksChosen } from "../image-flags.js";
import { openTrain } from "../learn-train.js";
import { startReserveShare } from "../reserve-dialog.js";
import { readLabelSummary } from "../review/review-scope.js";
import { NO_TAGS } from "../tag-filter.js";
import { clearMarks, readCounts } from "./data-flags.js";
import { paint } from "./data-paint.js";
import { FILTER_SEGMENTS, gridScope } from "./data-state.js";
import { paintTrash } from "./data-trash.js";

/**
 * Go to learning: Models > Train for boxes, polygons and masks (Data does not show their Learn button), else the
 * focus on the Learn button of the page.
 * @param {Object} s - the state of the page.
 */
export function openLearn(s) {
  if (isObjectType(s.project.type)) {
    openTrain(s.project.id);
    return;
  }
  s.learn.button.querySelector("button")?.focus();
}

/**
 * Read the three buckets of the scope and the suggestions per level, and show them on the review filter.
 * @param {Object} s - the state of the page.
 * @returns {Promise<void>} resolves when they are shown (the numbers stay when they cannot be read).
 */
export async function readReview(s) {
  const data = await readLabelSummary(typePath(s.project.id, s.project.type), s.scope, s.filter.classIds ?? []);
  if (data) {  // else the numbers on screen stay
    s.review = data.suggestions ? { ...data.suggestions, status: data.status ?? null } : null;
    s.reviewFilter.setCounts(s.review, s.currentModel);
  }
  if (s.filter.kind === "review" && BOX_TYPES.has(s.project.type)) {
    readLikely(s);
  }
}

/**
 * Read whether the version that suggests could say a box is Likely, so the review filter can say why none is.
 * @param {Object} s - the state of the page.
 * @returns {Promise<void>} resolves when the filter has it (it keeps what it had when it cannot be read).
 */
async function readLikely(s) {
  try {
    const out = await api(`${typePath(s.project.id, s.project.type)}/suggestions/summary`, { quiet: true });
    s.reviewFilter.setLikely(out.likely ?? null);
  } catch (error) {
    /* the note stays as it was */
  }
}

/**
 * Show the filter on screen: the bar and the address agree (another segment is a step Back undoes), the grid is
 * read again and so are the counts.
 * @param {Object} s - the state of the page.
 */
export function showFilter(s) {
  keepSegmentInRoute(s.filter);
  keepClassesInRoute(s.filter, s.classes);
  s.filters.set(s.filter);
  s.grid.reload(s.filter);  // first: the page must not count a list of the old filter as the whole project
  paint(s);
  readReview(s);
  readCounts(s);  // Flagged, Checked and Not checked count the classes chosen
}

/**
 * Show a state of the review filter: the grid is read again with it.
 * @param {Object} s - the state of the page.
 * @param {Object} state - the `ReviewState` (segment, level, includeReference).
 */
export function applyReview(s, state) {
  const classIds = s.filter.classIds ?? [];  // the classes stay: they work inside the segment
  if (state.segment === "labeled" && state.status) {
    s.filter = { kind: "status", classIds, status: [state.status] };  // a type of boxes: one state of the labeled images
  } else {
    s.filter = state.segment === null ? withClassIds(ALL, classIds) : { kind: state.segment, classIds, level: state.level, includeReference: state.includeReference };
  }
  showFilter(s);
}

/**
 * Take the classes out of the filter ("Show all classes" of an empty list); the segment stays.
 * @param {Object} s - the state of the page.
 */
export function showAllClasses(s) {
  s.filter = withClassIds(s.filter, []);
  showFilter(s);
}

/**
 * Take a filter chosen in the filter bar: a kind that is not a segment clears the review filter.
 * @param {Object} s - the state of the page.
 * @param {Object} next - the filter, `{kind, classIds, level?}`.
 */
export function onFilterChange(s, next) {
  s.filter = next;
  keepSegmentInRoute(s.filter);
  keepClassesInRoute(s.filter, s.classes);
  if (!FILTER_SEGMENTS.has(s.filter.kind) && s.filter.kind !== "status") {
    s.reviewFilter.set({ segment: null, level: null });
  }
  s.grid.reload(s.filter);  // first: the page must not count a list of the old filter as the whole project
  paint(s);
  readReview(s);  // the counts of the segments are of the classes chosen
  readCounts(s);  // and so are the ones of the marks
}

/**
 * Show every image again ("Show everything", or the segment on screen pressed again): the segment, the classes, the
 * tags, the flag and check, the image ids of a link and the file name search are cleared; the task or job chosen stays.
 * @param {Object} s - the state of the page.
 */
export function onEverything(s) {
  const searching = s.nameText !== "";
  const narrowed = searching || s.tags.names.length > 0 || s.ids.length > 0 || s.region !== "" || marksChosen(s.marks);
  s.filter = ALL;
  s.tags = NO_TAGS;
  s.tagFilter?.set(NO_TAGS);
  clearMarks(s, false);
  s.ids = [];
  s.region = "";
  s.idsText = "";
  s.idsChip.set(s.ids);
  s.textSearch.reset();
  s.reviewFilter.set({ segment: null, level: null });
  showFilter(s);
  window.history.replaceState(null, "", routeWithIds(window.location.hash, s.ids));
  if (searching) {
    s.imageSearch.clear();  // the grid is read again with the whole scope
  } else if (narrowed) {
    s.grid.setScope(gridScope(s, s.scope));
  }
}

/**
 * Open the same view in Label: the segment, the level and the classes go with the link; with no segment chosen
 * ("Show everything") Label shows every image too, never an empty list of suggestions.
 * @param {Object} s - the state of the page.
 */
export function openInLabel(s) {
  const state = s.reviewFilter.state();
  requestReview(s.project.id, { segment: state.segment ?? null, level: state.level, includeReference: state.includeReference });
  window.location.hash = routeWithClasses(sectionHref("label", s.scope.task, s.scope.job), s.filter.classIds ?? [], s.classes);  // the classes go with the link
}

/**
 * Read the grid and the counts again after the model learned something.
 * @param {Object} s - the state of the page.
 */
export function onLearned(s) {
  s.outlines?.forget();  // the new suggestions may have the level of the ones they replace
  s.grid.reload(s.filter);
  readReview(s);
}

/**
 * Take the state of the model: which one the suggestions come from, and whether any exists.
 * @param {Object} s - the state of the page.
 * @param {{current: number|null, models: Object[]}} data - what the Learn panel read.
 */
export function onModelState(s, data) {
  s.currentModel = data.current ?? data.models[0]?.number ?? null;
  s.reviewFilter.setModel(data.models.length > 0);
  s.reviewFilter.setCounts(s.review, s.currentModel);
}

/**
 * Read again everything that counts the images, after an action changed them (a label, a role, the trash, a task):
 * the tasks (the header and the job select), the review chips, the images kept to measure, the Learn panel and the
 * counts of the flag chips.
 * @param {Object} s - the state of the page.
 * @param {boolean} [grid=true] - read the grid again too (false when the caller already took the images out).
 */
export function refreshData(s, grid = true) {
  if (grid) {
    s.outlines?.forget();  // new suggestions may leave the counts of a tile as they were
    s.grid.reload(s.filter);
  }
  s.taskPanel.reload();
  readReview(s);
  s.referenceBar.reload();
  s.learn.refresh();
  readCounts(s);
  paintTrash(s);
}

/**
 * Open the dialog that keeps a share of the labelled images to measure.
 * @param {Object} s - the state of the page.
 */
export function reserveShare(s) {
  startReserveShare({ project: s.project, onDone: () => refreshData(s) });
}
