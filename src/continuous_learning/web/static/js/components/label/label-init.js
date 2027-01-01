/**
 * How the Label screen starts: its state, the reads it waits for and the parts it builds.
 * @module components/label/label-init
 */

import { api, ApiError, errorText } from "../../shell/api.js";
import { sectionHref } from "../../shell/current-project.js";
import { setScreenVariant } from "../../shell/help-dialog.js";
import {
  classIdsFromRoute,
  keepClassesInRoute,
  takeRequestedReview,
} from "../../shell/image-filter.js";
import { readRecent } from "../../shell/recent-classes.js";
import { readSetting, writeSetting } from "../../shell/store.js";
import { showToast } from "../../shell/toast.js";
import { ANOMALY, typePath } from "../../shell/types.js";
import { createAnomalyMap } from "../anomaly-map.js";
import { createAnomalyRegion } from "../anomaly-region.js";
import { createClassPicker } from "../class-picker.js";
import { createFilterBar } from "../filter-bar.js";
import { createImageTune } from "../image-tune.js";
import { createLabelCanvas } from "./label-canvas.js";
import { showNoWork } from "./label-empty.js";
import { labelFlagSection } from "./label-flags.js";
import { labelNotes, notesTab } from "./label-notes.js";
import { createLabelInfo } from "./label-info.js";
import { createGoalLine } from "../goal-status.js";
import { createLabelProgress } from "./label-progress.js";
import { keepPlace, placeFromRoute } from "./label-place.js";
import { createFrameRange } from "./label-frame-range.js";
import { createFrameRuler } from "./label-frames.js";
import { createLabelQueue } from "./label-queue.js";
import { readOpening, reopenScope, showLabelError } from "./label-scope.js";
import { createLabelSession } from "./label-session.js";
import { createSuggestionOutline, createSuggestions } from "./label-suggestion.js";
import { labelTagSection, queueTagFilter } from "./label-tags.js";
import { createLabelTabs } from "./label-tabs.js";
import { createToolRail } from "./label-tools.js";
import { createLearnPanel } from "../learn-panel.js";
import { createProvenanceLegend } from "../provenance-legend.js";
import { createLikelyNote } from "../likely-choice.js";
import { createReviewFilter, SEGMENTS } from "../review/review-filter.js";
import { clearOrphans } from "../review/review-orphans.js";
import { askedFilter, reviewSegment, segmentFilter, showEverything } from "../review/review-scope.js";
import { createScopeBar, scopeQuery, WHOLE } from "../scope-bar.js";
import { assign, createClass } from "./label-answer.js";
import { checkScopeChanged, isChecking } from "./label-check.js";
import { AUTO_KEY, ORDER_KEY, QUEUE_KEY, QUEUE_OPEN_FROM, TAB_KEY } from "./label-config.js";
import { readScope } from "./label-helpers.js";
import { isMultiLabel, markNone, queueAdapter } from "./label-multi.js";
import { changeScope, setQueueOpen, showImage } from "./label-nav.js";
import { describeClass, paintCurrent, paintLegend, paintQueue, paintSave, paintZoom, showListEmpty, showNewer } from "./label-paint.js";
import {
  applyReview,
  forget,
  openBatch,
  refreshSummary,
  scheduleSummary,
  showChosenLevel,
} from "./label-review.js";
import { q } from "./label-state.js";

/**
 * Read the classes, the paths and the scope of the screen.
 * @param {Object} s - the state of the screen.
 */
export function initScope(s) {
  s.classes = s.project.classes;
  s.multi = isMultiLabel(s.project);  // several classes per image: a class is added or taken out
  s.byId = new Map(s.classes.map((item) => [item.id, item]));
  s.base = typePath(s.project.id, s.project.type);
  s.queueScope = { type: s.project.type, ...(s.scope ? scopeQuery(s.scope) : {}) };
  s.scopeMemory = `label_scope_${s.project.id}`;  // "project", "<task>" or "<task>/<job>": where Label opens next time
  s.scopeInfo = null;
  s.tasks = [];
}

/**
 * Read the tasks of the project (the screen still works without them).
 * @param {Object} s - the state of the screen.
 */
export async function loadTasks(s) {
  try {
    s.tasks = (await api(`/api/projects/${s.project.id}/tasks?type=${encodeURIComponent(s.project.type)}`, { quiet: true })).tasks;
  } catch (error) {
    if (!(error instanceof ApiError)) {
      throw error;
    }
  }
}

/**
 * Open the task or job the person chose last time, when the page was opened without one (see `reopenScope`). The
 * request of another page is taken here, so a request keeps the whole project.
 * @param {Object} s - the state of the screen.
 * @returns {Promise<boolean>} true when the page was sent to that scope (nothing more is drawn here).
 */
export async function restoreScope(s) {
  s.requested = takeRequestedReview(s.project.id);
  const saved = await reopenScope(s, s.requested !== null);
  if (saved !== null) {
    window.location.replace(sectionHref("label", saved.task, saved.job));  // the router draws the page again on it
    return true;
  }
  return false;
}

/**
 * Read the numbers of the scope and the review buckets with one request, then show the empty states; the placeholder
 * of the page stays until they are in.
 * @param {Object} s - the state of the screen (`initReview` has set its classes).
 * @returns {Promise<boolean>} false when the screen shows an error or an empty state instead, or the person left.
 */
export async function loadSummary(s) {
  try {
    if (s.scope) {
      s.scopeInfo = await readScope(s.project.id, s.project.type, s.scope);
    }
    const opening = await readOpening(s.base, s.project, s.scope, s.classIds, false);
    s.summary = opening.summary;
    s.review = opening.review?.suggestions ?? null;
  } catch (error) {
    q(s, "#label-loading").hidden = true;
    showLabelError(s.root, error instanceof ApiError ? errorText(error) : String(error), s.project.id, s.scope !== null);
    return false;
  }
  q(s, "#label-loading").hidden = true;
  if (s.signal.aborted) {
    return false;
  }
  return !showNoWork(s.root, s.signal, s.summary, s.classes, s.scope);
}

/**
 * Start the review state: what the person asked for, the order, the classes and what the answers took out.
 * @param {Object} s - the state of the screen.
 */
export function initReview(s) {
  // "Review these in Label" of Data, an Overview count, or the place kept in the address (Back, a reload)
  s.asked = s.requested ?? placeFromRoute(window.location.hash);
  s.includeHeld = Boolean(s.asked?.includeReference);
  s.orderKey = `${ORDER_KEY}.${s.project.id}.${s.project.type}`;
  const kept = readSetting(s.orderKey, "default");
  s.order = kept === "useful" || (kept === "different" && s.project.type === ANOMALY) ? kept : "default";
  s.classIds = classIdsFromRoute(window.location.hash, s.classes);  // `?class=c001,c004`: the same view as in Data
  s.hasModel = true;
  /** What the last answers took out of the review list, to put back on undo: image id -> {image, index, suggestion}. */
  s.answered = new Map();
  /** Images kept to measure whose suggestion the person asked to see. */
  s.revealed = new Set();
}

/**
 * Start the view state: the filter, the recent classes, the timers and the progress bar.
 * @param {Object} s - the state of the screen.
 */
export function initView(s) {
  /** The version whose suggestions the list on screen shows; a newer one is offered with Show, never swapped in. */
  s.loadedModel = s.review?.model ?? null;
  s.filter = s.asked
    ? askedFilter(s, s.asked)
    : segmentFilter(s, s.review && s.review.to_label === 0 ? (s.review.to_review > 0 ? "review" : "labeled") : "to_label");
  keepClassesInRoute(s.filter, s.classes);
  s.retryLast = null;
  s.recent = readRecent(s.project.id);
  s.summaryTimer = null;
  s.endNote = false;  // true while the note on screen is the end of the list: it is written again when the counts change
  s.autoAdvance = readSetting(AUTO_KEY, "on") !== "off";
  s.progress = createLabelProgress({ classes: s.classes, hint: "ui.label.progress.hint_image" });
  q(s, "#label-progress").append(s.progress.element);
  s.goal = createGoalLine(s.project, { withPace: true, className: "label-goal-line" });
  q(s, "#label-goal").append(s.goal.element);
  s.goal.refresh();
}

/**
 * Build the filter bar, the review filter and the strip of held images.
 * @param {Object} s - the state of the screen.
 */
export function buildFilters(s) {
  s.filters = createFilterBar({
    projectId: s.project.id,
    type: s.project.type,
    classes: s.classes,
    kinds: false,
    after: queueTagFilter(s, s.queueScope),
    onChange: (...args) => filterChosen(s, ...args),
  });
  s.filters.set(s.filter);
  q(s, "#label-filters").append(s.filters.element);
  s.reviewFilter = createReviewFilter({
    ordering: true,
    different: s.project.type === ANOMALY,
    onChange: (...args) => applyReview(s, ...args),
    onShow: (...args) => showNewer(s, ...args),
    onClear: (count) => clearOrphans(s.base, count, () => showNewer(s, null)),
    onBatch: () => openBatch(s),
    scope: () => s.scope,
    onEverything: () => showEverything(s),
    endInLevels: true,
  });
  s.reviewFilter.set({ segment: reviewSegment(s.filter), level: s.filter.level ?? null, includeReference: s.includeHeld, order: s.order });
  s.reviewFilter.setCounts(s.review, s.loadedModel);
  q(s, "#label-layout").before(s.reviewFilter.element);
  s.likelyNote = createLikelyNote(s.project.id, s.project.type, true);  // the Likely level chosen in Evaluate
  s.reviewFilter.element.append(s.likelyNote.element);
  showChosenLevel(s);
}

/**
 * Another filter was chosen: keep its classes in the address and read the list and the counts again.
 * @param {Object} s - the state of the screen.
 * @param {Object} next - the filter chosen.
 */
function filterChosen(s, next) {
  s.filter = next;
  s.classIds = next.classIds ?? [];
  keepClassesInRoute(s.filter, s.classes);
  if (!SEGMENTS.includes(s.filter.kind)) {
    s.reviewFilter.set({ segment: null, level: null });
  }
  if (isChecking(s)) {
    checkScopeChanged(s);  // "Check labels" walks the classes chosen now, counted from 0
  }
  s.queue.reload(s.filter);
  refreshSummary(s);  // the counts of the segments are of the classes chosen
}

/**
 * Build the session, the canvas, the tool rail, the anomaly layers and the image adjustments.
 * @param {Object} s - the state of the screen.
 */
export function buildStage(s) {
  s.session = createLabelSession({ projectId: s.project.id, type: s.project.type, onSave: (...args) => paintSave(s, ...args), onSettled: () => scheduleSummary(s) });
  s.canvas = createLabelCanvas({ onZoom: (...args) => paintZoom(s, ...args), onSwipe: (step) => s.queue.move(step) });
  q(s, "#label-canvas").append(s.canvas.element);
  s.queueOpen = (readSetting(QUEUE_KEY) ?? (window.matchMedia(QUEUE_OPEN_FROM).matches ? "open" : "closed")) === "open";
  // the tool rail: the queue button, then the image adjustments (classification has no tool to switch)
  s.rail = createToolRail({
    items: [
      { id: "queue", icon: "queue", label: "ui.label.queue.show", pressed: s.queueOpen, onClick: () => setQueueOpen(s, !s.queueOpen) },
      ...(s.project.type === ANOMALY ? [{ id: "where", icon: "layers", label: "ui.anomaly.where.label", keys: "M", onClick: () => s.where.toggle() }] : []),
      { id: "tune", icon: "sliders", label: "ui.label.tune.open", onClick: () => s.tune.toggle() },
      // last: it is hidden on an image that came with no mask, and nothing below it moves
      ...(s.project.type === ANOMALY ? [{ id: "region", icon: "eye", label: "ui.anomaly.region.label", keys: "D", pressed: true, onClick: () => s.region.toggle() }] : []),
    ],
  });
  q(s, "#label-rail").append(s.rail.element);
  // the Help of the top bar explains Normal and the M and D overlays on an anomaly project, and the classes that are
  // added or taken out when an image can have several
  setScreenVariant(s.project.id, "label", s.project.type === ANOMALY ? "label_anomaly" : s.multi ? "label_multi" : null);
  // "Show where" (anomaly only): the score map in the heatmap layer; off by default, remembered per project
  s.where = s.project.type === ANOMALY
    ? createAnomalyMap({
      projectId: s.project.id,
      base: s.base,
      layer: s.canvas.layer("heatmap"),
      onChange: (...args) => whereChanged(s, ...args),
      onBlocked: (text) => showToast(text, { plain: true }),
      hasVersion: () => s.loadedModel !== null,
    })
    : null;
  // "Defect region" (anomaly only): the mask that came with the image, shown over it; on by default
  s.region = s.project.type === ANOMALY
    ? createAnomalyRegion({
      projectId: s.project.id,
      layer: s.canvas.layer("labels"),
      onChange: (...args) => regionChanged(s, ...args),
      onBlocked: (text) => showToast(text, { plain: true }),
    })
    : null;
  if (s.where) {
    q(s, "#label-work").append(s.where.legend);
  }
  s.tune = createImageTune({
    projectId: s.project.id,
    onChange: (...args) => tuneChanged(s, ...args),
    onToggle: (open) => s.rail.setPressed("tune", open),
  });
  q(s, "#label-work").append(s.tune.element, s.tune.badge);
}

/**
 * The Where layer changed: press or turn off its tool, saying why it cannot be used.
 * @param {Object} s - the state of the screen.
 * @param {{on: boolean, reason: string|null}} where - whether Where is on and why it cannot be.
 */
function whereChanged(s, { on, reason }) {
  s.rail.setPressed("where", on && reason === null);
  s.rail.setDisabled("where", reason !== null, reason === null ? "" : s.where.reasonKey(reason));
}

/**
 * The region tool changed: press or show its tool, and say when the mask marks nothing.
 * @param {Object} s - the state of the screen.
 * @param {{on: boolean, available: boolean, empty?: boolean}} region - whether the region tool is on, can be used,
 *   and whether the mask of the image marks nothing (said after its name, which stays the same).
 */
function regionChanged(s, { on, available, empty = false }) {
  s.rail.setPressed("region", on && available);
  s.rail.setHidden("region", !available);
  s.rail.setNote("region", empty ? "ui.anomaly.region.empty" : "");
}

/**
 * The image adjustments changed: apply them to the canvas and mark the tool.
 * @param {Object} s - the state of the screen.
 * @param {Object|null} values - the tuning of the image (null: none).
 */
function tuneChanged(s, values) {
  s.canvas.setTune(values);
  s.rail.setMarked("tune", values !== null);
}

/**
 * Show the image the queue selected and keep its place in the address (Back, a reload).
 * @param {Object} s - the state of the screen.
 * @param {number} index - its position (-1: none).
 * @param {Object|null} image - the image.
 */
function showImageAndPlace(s, index, image) {
  showImage(s, index, image);
  keepPlace(s);
}

/**
 * Build the queue and the legend of provenance.
 * @param {Object} s - the state of the screen.
 */
export function buildQueue(s) {
  s.queue = createLabelQueue({
    projectId: s.project.id,
    signal: s.signal,
    classes: s.classes,
    scope: s.queueScope,
    onSelect: (...args) => showImageAndPlace(s, ...args),
    onChange: () => paintQueue(s),
    adapt: queueAdapter(s),
    settle: () => s.session.settled(),
  });
  q(s, "#label-queue").append(s.queue.element);
  s.frames = createFrameRuler(s.queue, s.signal);
  q(s, ".label-toolbar").prepend(s.frames.element);  // a line of its own above the buttons
  s.range = createFrameRange({
    ruler: s.frames,
    queue: s.queue,
    projectId: s.project.id,
    type: s.project.type,
    nameOf: (classId) => s.byId.get(classId)?.name ?? classId,
    onDone: () => rangeGiven(s),
  });
  s.legend = createProvenanceLegend();
  q(s, "#label-queue").append(s.legend.element);
}

/**
 * Read the list and the counts again after a class was given to a range of frames, with the image on screen kept
 * where it is.
 * @param {Object} s - the state of the screen.
 * @returns {Promise<boolean>} resolves when the list is in.
 */
async function rangeGiven(s) {
  const image = s.queue.current();
  const loaded = await s.queue.reload(s.filter, image ? { id: image.id, index: s.queue.index() } : null);
  s.frames.reread();
  await refreshSummary(s);
  return loaded;
}

/**
 * Build the info, the suggestions, the learn panel, the tabs and the class picker.
 * @param {Object} s - the state of the screen.
 */
export function buildPanels(s) {
  paintLegend(s);
  s.flag = labelFlagSection(s, q(s, "#label-flag-badge"));
  s.notes = labelNotes(s, q(s, "#label-flag-badge"));
  s.info = createLabelInfo({ onForget: (...args) => forget(s, ...args), tags: labelTagSection(s), flag: s.flag, notes: s.notes });
  s.suggestions = createSuggestions({ projectId: s.project.id, type: s.project.type });
  s.outline = createSuggestionOutline(s.canvas.element);
  /** The suggestion of the image on screen while nobody has labeled it (null otherwise). */
  s.openSuggestion = null;
  /** The id of the image whose suggestion is being read (null when none is). */
  s.loadingSuggestion = null;
  s.learn = createLearnPanel({
    projectId: s.project.id,
    type: s.project.type,
    multiLabel: s.project.multi_label === true,
    fold: true,
    autoLearn: true,
    goalLine: true,  // the goal line of the header says how many Normal images to label
    signal: s.signal,
    onLearned: () => refreshSummary(s),  // a new version is offered with Show (see `checkVersion`), never swapped in
    onState: (...args) => versionsRead(s, ...args),
    onBusy: (busy) => s.reviewFilter?.setLearning(busy),
    onPaused: (paused) => s.reviewFilter?.setPaused(paused),
  });
  q(s, "#label-learn").append(s.learn.button);
  q(s, "#label-auto").append(s.learn.autoBar);  // fold + autoLearn always draw the bar
  q(s, "#label-learn-card").append(s.learn.card);
  s.tabs = createLabelTabs({
    tabs: [
      { id: "classes", label: "ui.label.classes", panel: q(s, "#label-panel-classes") },
      { id: "info", label: "ui.label.tab.info", panel: s.info.element },
      notesTab(s),
    ],
    initial: readSetting(`${TAB_KEY}.${s.project.id}`, "classes"),  // each project keeps its own tab
    onChange: (id) => writeSetting(`${TAB_KEY}.${s.project.id}`, id),
  });
  q(s, "#label-panel-info").remove();
  q(s, "#label-tabs").append(s.tabs.element);
  s.picker = createClassPicker({
    classes: s.classes,
    counts: s.summary.per_class,
    recent: s.recent,
    currentId: s.multi ? [] : null,
    describe: (...args) => describeClass(s, ...args),
    onPick: (item, how) => assign(s, item, how),
    onEscape: () => s.canvas.element.focus({ preventScroll: true }),  // the keys go back to the image
    onCreate: (...args) => createClass(s, ...args),
  });
  q(s, "#label-picker-host").append(s.picker.element);
  q(s, "#label-none").addEventListener("click", () => markNone(s, "click"), { signal: s.signal });
  s.progress.update(s.summary);
}

/**
 * The panels read the versions: offer what needs one ("Show suggestion", the empty list) once one exists.
 * @param {Object} s - the state of the screen.
 * @param {{models: Array}} data - what the panels read (the versions).
 */
function versionsRead(s, data) {
  const had = s.hasModel;
  s.hasModel = data.models.length > 0;
  s.reviewFilter.setModel(s.hasModel);
  if (had !== s.hasModel && s.queue?.state().total === 0) {
    showListEmpty(s);  // an empty list drawn before the models were read says "Learn first", not "all reviewed"
  } else if (had !== s.hasModel && s.queue?.current()) {
    paintCurrent(s);  // "Show suggestion" is offered only once a version can suggest
  }
}

/**
 * Build the bar that changes the task or the job.
 * @param {Object} s - the state of the screen.
 */
export function buildScopeBar(s) {
  s.scopeBar = createScopeBar({ projectId: s.project.id, type: s.project.type, onChange: (...args) => changeScope(s, ...args) });
  s.scopeBar.setTasks(s.tasks);
  s.scopeBar.set(s.scope ?? WHOLE);
}
