/**
 * The widgets of the box Label screen, built in steps (header, stage, review, rail, panels, bottom bar, scope) and the buttons and the language change wired to them.
 * @module components/boxes/box-build
 */

import { el } from "../../shell/dom.js";
import { formatNumber } from "../../shell/format.js";
import { t } from "../../shell/i18n.js";
import { icon } from "../../shell/icons.js";
import { readSetting, writeSetting } from "../../shell/store.js";
import { anchorToasts } from "../../shell/toast.js";
import { isObjectType, typePath } from "../../shell/types.js";
import { createErrorLayer } from "./box-error-layer.js";
import { createBoxSession } from "./box-session.js";
import { followTrack } from "./box-track-follow.js";
import { createTrackPanel, fillTrack } from "./box-track-panel.js";
import { createBoxThreshold } from "./box-threshold.js";
import { createClassPicker } from "../class-picker.js";
import { createDrawMode } from "../draw-mode.js";
import { createFilterBar } from "../filter-bar.js";
import { createGoalLine } from "../goal-status.js";
import { createImageTune } from "../image-tune.js";
import { createLabelCanvas } from "../label/label-canvas.js";
import { isIssues, paintIssuesFilter } from "../geometry-filter.js";
import { paintGeometryWords } from "../geometry-strip.js";
import { paintCheck, paintWhich } from "../label/label-check.js";
import { readNewClasses } from "../label/label-classes.js";
import { wireGoto } from "../label/label-goto.js";
import { labelFlagSection } from "../label/label-flags.js";
import { labelNotes, notesTab } from "../label/label-notes.js";
import { createLabelInfo } from "../label/label-info.js";
import { createLabelProgress } from "../label/label-progress.js";
import { keepPlace } from "../label/label-place.js";
import { createFrameRuler } from "../label/label-frames.js";
import { createLabelQueue } from "../label/label-queue.js";
import { labelTagSection, queueTagFilter } from "../label/label-tags.js";
import { createLabelTabs } from "../label/label-tabs.js";
import { createToolRail, TOOLS } from "../label/label-tools.js";
import { createLearnPanel } from "../learn-panel.js";
import { createMaskReview } from "../shapes/mask-review.js";
import { createMaskThreshold } from "../shapes/mask-threshold.js";
import { createPolygonEditor } from "../shapes/polygon-editor.js";
import { createReviewFilter } from "../review/review-filter.js";
import { clearOrphans } from "../review/review-orphans.js";
import { askedImage, reviewSegment, showEverything } from "../review/review-scope.js";
import { createScopeBar, scopeQuery, WHOLE } from "../scope-bar.js";
import { createShapeList } from "../shapes/shape-list.js";
import { createBoxEditor } from "./box-editor.js";
import { createBoxReview } from "./box-review.js";
import { acceptAll, deleteSelection, forgetRejected, useRegionSuggestion } from "./box-answers.js";
import { buildCopyButton } from "./box-copy.js";
import { buildCopyPick } from "./box-copy-pick.js";
import { applyReview, createClass, maskUrl, openAbove, openBatch, readSteps, refreshSummary, segmentService, showNewer } from "./box-data.js";
import { closeDraw, deleteRow, digitOf, duplicateSelected, filterChanged, hideAll, hoverRow, modelSeen, openDraw, pickedSuggestion, reviewChanged, rowsVisibility, scopeChanged, selectBox, selectRow, swipeImage, thresholdChanged, tuneChanged } from "./box-hooks.js";
import { askConflict, changed, readCurrentAgain, removeAllBoxes, reviewSaved, saved, toggleAbsent, toggleComplete, travel } from "./box-marks.js";
import { canLeave, chooseClass, cycleFill, imageGone, keysBackToImage, setQueueOpen, setTool, showImage, visible } from "./box-nav.js";
import { announce, currentState, paintButtons, paintHelp, paintNextReady, paintQueue, paintSave, paintScope, paintZoom } from "./box-paint.js";
import { AUTO_KEY, HELP_NOTE, QUEUE_KEY } from "./box-state.js";
import { paintCanvasKeys, paintStrip } from "./box-strip.js";

const TAB_KEY = "label_box_tab";
const QUEUE_OPEN_FROM = "(min-width: 1600px)";
/** The save of a segmentation type starts this long after the last change (a brush stroke). */
const MASK_SAVE_DELAY_MS = 800;

/**
 * Build the progress, the filter bar and the review filter of the header.
 * @param {Object} s - the state of the screen (`createState`).
 */
export function buildHeader(s) {
  s.progress = createLabelProgress({ classes: s.classes, words: s.say });
  s.q("#label-progress").append(s.progress.element);
  s.goal = createGoalLine(s.project, { withPace: true, className: "label-goal-line" });
  s.q("#label-goal").append(s.goal.element);
  s.goal.refresh();
  s.queueScope = { type: s.project.type, ...(s.scope ? scopeQuery(s.scope) : {}) };
  s.filters = createFilterBar({
    projectId: s.project.id,
    type: s.project.type,
    classes: s.classes,
    kinds: false,
    after: queueTagFilter(s, s.queueScope),
    onChange: (next) => filterChanged(s, next),
  });
  s.filters.set(s.filter);
  s.q("#label-filters").append(s.filters.element);
  s.reviewFilter = createReviewFilter({
    boxes: true,
    words: s.say,
    ordering: true,
    onChange: (state) => applyReview(s, state),
    onShow: (model) => showNewer(s, model),
    onClear: (count) => clearOrphans(s.base, count, () => showNewer(s, null)),
    onEverything: () => showEverything(s),
    listsEverything: () => !isIssues(s),
    endInLevels: true,
  });
  s.reviewFilter.set({ segment: reviewSegment(s.filter), level: s.filter.level ?? null, status: s.filter.status?.[0] ?? null, includeReference: s.includeHeld, order: s.order });
  s.reviewFilter.setCounts(s.counts, s.loadedModel);
  s.q("#label-layout").before(s.reviewFilter.element);
}

/**
 * Build the canvas and the session that saves the boxes.
 * @param {Object} s - the state of the screen (`createState`).
 */
export function buildStage(s) {
  s.canvas = createLabelCanvas({
    onZoom: (zoom) => paintZoom(s, zoom),
    onSwipe: (step) => swipeImage(s, step),  // a slip of the finger never changes the image while drawing
    onDoubleTap: () => !s.draw.isOpen() && s.draw.open(),
  });
  s.canvas.element.tabIndex = 0;
  s.canvas.element.setAttribute("role", "application");
  s.canvas.element.setAttribute("aria-describedby", "label-canvas-keys");
  s.canvasKeys = el("p", { class: "sr-only", id: "label-canvas-keys" });
  paintCanvasName(s);
  s.q("#label-canvas").append(s.canvas.element, s.canvasKeys);
  s.session = createBoxSession({
    projectId: s.project.id,
    type: s.project.type,
    shapes: s.shaped,
    onSave: (state, error) => paintSave(s, state, error),
    onSaved: (imageId, state) => saved(s, imageId, state),
    onConflict: (imageId, theirs, mine, base) => askConflict(s, imageId, theirs, mine, base),
    onGone: (imageId, error) => imageGone(s, imageId, error),
    // a painted mask sends its PNG, at the size of the image; the save waits a little longer after a stroke
    maskPng: (imageId, item, before) => s.editor.maskPng(item, before, maskUrl(s, imageId, item.id)),
    delay: s.shaped ? MASK_SAVE_DELAY_MS : undefined,
  });
}

/**
 * Build the editor of the boxes (or of the polygons and masks of a segmentation type) in the canvas.
 * @param {Object} s - the state of the screen (`createState`).
 */
export function buildEditor(s) {
  s.editor = s.shaped ? createPolygonEditor({
    host: s.canvas.layer("labels"),
    onCommit: (boxes, kind, keyed) => changed(s, boxes, kind, keyed),
    onSelect: (id, ids) => selectBox(s, id, ids),
    onHover: (id) => s.shapes.setHover(id),
    currentClass: () => s.byId.get(s.currentId) ?? null,
    classOf: (id) => s.byId.get(id),
    digitOf: (id) => digitOf(s, id),
    maskUrl: (id) => maskUrl(s, s.queue.current()?.id ?? "", id),
    announce: (text) => announce(s, text),
    segment: segmentService(s),
    hasRegion: () => s.review.list().some((item) => item.kind === "region"),
    hasGuesses: () => s.review.list().length > 0,
    useRegion: () => useRegionSuggestion(s),
    onNextReady: (on) => paintNextReady(s, on),
    onMaskRead: () => s.shapes.refresh(),
  }) : createBoxEditor({
    host: s.canvas.layer("labels"),
    onCommit: (boxes, kind, keyed) => changed(s, boxes, kind, keyed),
    onSelect: (id, ids) => selectBox(s, id, ids),
    onHover: (id) => s.shapes.setHover(id),
    currentClass: () => s.byId.get(s.currentId) ?? null,
    classOf: (id) => s.byId.get(id),
    digitOf: (id) => digitOf(s, id),
    suggestionAt: (point) => s.review.hasAt(point),  // with the Box tool a click on a suggestion selects it
    pickSuggestion: (point) => s.review.pickAt(point),
  });
  s.editor.setFill(s.fill);
  if (s.shaped) {
    s.q("#label-canvas").append(s.editor.hud);
    // in the row of the name and the state strip: with a geometry warning the options join their line (label.css)
    s.q("#label-current").after(s.editor.options);
    // Add or Cut picked with another tool on takes the polygon tool, as M does
    s.editor.options.addEventListener("click", (event) => {
      if (event.target.closest(".poly-mode") && s.editor.tool() !== "polygon") {
        setTool(s, "polygon");
      }
    }, { signal: s.signal });
  }
}

/**
 * Build the threshold bar, the layer of the errors of the model and the review of the suggested boxes.
 * @param {Object} s - the state of the screen (`createState`).
 */
export function buildReview(s) {
  s.threshold = (s.shaped ? createMaskThreshold : createBoxThreshold)({
    projectId: s.project.id,
    onChange: (value) => thresholdChanged(s, value),
    onAcceptAll: () => acceptAll(s),
    onBatch: () => openBatch(s),
    onAbove: (score) => openAbove(s, score),
    isComplete: () => Boolean(currentState(s)?.complete),
    scope: () => s.scope,
  });
  s.errorLayer = createErrorLayer({
    host: s.canvas.layer("errors"),
    base: typePath(s.project.id, s.project.type),
    imageId: () => s.queue.current()?.id ?? null,
    onChange: () => undefined,
    words: s.say,
    comparable: !s.shaped,  // the server compares boxes only
  });
  s.review = (s.shaped ? createMaskReview : createBoxReview)({
    levels: s.shaped ? s.threshold.levels() : undefined,  // every level: the slider alone decides how many are shown
    host: s.canvas.layer("suggestions"),
    projectId: s.project.id,
    type: s.project.type,
    session: s.session,
    classOf: (id) => s.byId.get(id),
    imageId: () => s.queue.current()?.id ?? null,
    onChange: () => reviewChanged(s),
    onSaved: (imageId, state) => reviewSaved(s, imageId, state),
    onChanged: (model) => modelSeen(s, model),
    announce: (text) => announce(s, text),
    onPick: () => pickedSuggestion(s),  // the strip and Delete go to the suggestion
    onHover: (id) => s.shapes.setHover(id, true),
  });
}

/**
 * Build the tool rail, the image adjustments and Draw mode.
 * @param {Object} s - the state of the screen (`createState`).
 */
export function buildRail(s) {
  s.queueOpen = (readSetting(QUEUE_KEY) ?? (window.matchMedia(QUEUE_OPEN_FROM).matches ? "open" : "closed")) === "open";
  s.rail = createToolRail({
    items: [
      { id: "queue", icon: "queue", label: "ui.label.queue.show", pressed: s.queueOpen, onClick: () => setQueueOpen(s, !s.queueOpen) },
      ...(TOOLS[s.project.type] ?? []).map((tool) => ({ ...tool, pressed: tool.id === s.firstTool, onClick: () => setTool(s, tool.id) })),
      { id: "tune", icon: "sliders", label: "ui.label.tune.open", onClick: () => s.tune.toggle() },
    ],
  });
  s.q("#label-rail").append(s.rail.element);
  s.tune = createImageTune({
    projectId: s.project.id,
    onChange: (values) => tuneChanged(s, values),
    onToggle: (open) => s.rail.setPressed("tune", open),
  });
  s.q("#label-work").append(s.tune.element, s.tune.badge);
  s.toolBeforeDraw = s.firstTool;
  s.draw = createDrawMode({
    words: s.say,
    stage: s.q(".label-stage"),
    work: s.q("#label-work"),
    signal: s.signal,
    tools: (TOOLS[s.project.type] ?? []).map((tool) => tool.id),
    onOpen: () => openDraw(s),
    onClose: () => closeDraw(s),
    onTool: (tool) => setTool(s, tool),
    onUndo: () => travel(s, true),
    onComplete: () => toggleComplete(s, true),
    onPeek: (on) => s.editor.setPeek(on),
    onDuplicate: () => duplicateSelected(s),
    onDelete: () => deleteSelection(s),
    moreItems: () => [
      { label: t("ui.draw.previous"), icon: "back", disabled: s.queue.index() <= 0, onSelect: () => s.queue.move(-1) },
      { label: t("ui.draw.next"), icon: "open", disabled: s.queue.index() < 0 || s.queue.index() >= s.queue.state().total - 1, onSelect: () => s.queue.move(1) },
      ...(s.shaped && s.editor.brush.active() ? [{ label: t("ui.brush.holes"), icon: "brush", onSelect: () => s.editor.brush.fillHoles() }] : []),
      { label: s.say("ui.boxes.redo"), icon: "redo", disabled: s.redo.disabled, onSelect: () => travel(s, false) },
      { label: s.say("ui.boxes.delete_all", { count: formatNumber(s.editor.boxes().length) }), icon: "trash", disabled: s.editor.boxes().length === 0, onSelect: () => removeAllBoxes(s) },
    ],
  });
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
 * Build the queue, the Info and Learn panels, the Shapes list, the tabs and the class picker.
 * @param {Object} s - the state of the screen (`createState`).
 */
export function buildPanels(s) {
  s.queue = createLabelQueue({ projectId: s.project.id, signal: s.signal, classes: s.classes, scope: s.queueScope, onSelect: (index, image) => showImageAndPlace(s, index, image), onChange: () => paintQueue(s), canLeave: () => canLeave(s), words: s.say });
  s.q("#label-queue").append(s.queue.element);
  s.frames = createFrameRuler(s.queue, s.signal);
  s.q(".label-toolbar").prepend(s.frames.element);  // a line of its own above the buttons
  s.errorLayer.setModel(s.loadedModel);  // after the queue: the layer asks which image is on screen as it opens
  s.flag = labelFlagSection(s, s.q("#label-flag-badge"));
  s.notes = labelNotes(s, s.q("#label-flag-badge"), { selected: () => s.editor.selected()?.id ?? null, describeShape: (id) => shapeWords(s, id) });
  s.info = createLabelInfo({ onForget: (classId) => forgetRejected(s, classId), tags: labelTagSection(s), flag: s.flag, notes: s.notes });
  s.learn = createLearnPanel({
    projectId: s.project.id,
    type: s.project.type,
    fold: true,
    autoLearn: true,
    toTrain: isObjectType(s.project.type),  // boxes, polygons and masks learn in Models > Train, as in Data
    signal: s.signal,
    onLearned: () => refreshSummary(s),  // a new version is offered with Show (see `checkVersion`), never swapped in
    onBusy: (busy) => s.reviewFilter?.setLearning(busy),
    onPaused: (paused) => s.reviewFilter?.setPaused(paused),
  });
  s.q("#label-learn").append(s.learn.button);
  s.q("#label-auto").append(s.learn.autoBar);  // fold + autoLearn always draw the bar
  s.q("#label-learn-card").append(s.learn.card);
  s.follow = { consent: segmentService(s).consent };  // the download question of the weights, as click-to-segment
  s.tracks = createTrackPanel({
    projectId: s.project.id,
    type: s.project.type,
    shaped: s.shaped,
    nameOf: (id) => s.byId.get(id)?.name ?? id,
    onTrack: (id, track) => s.editor.setTrack(id, track),
    onConfirm: (id) => s.editor.confirmFilled(id),
    onFill: (track) => fillTrack(s, track),
    onFollow: (track, direction) => followTrack(s, track, direction),
  });
  s.shapes = createShapeList({
    classOf: (id) => s.byId.get(id),
    describe: (box, guess) => (guess ? s.review.describeOne(box.id) : s.editor.describe(box)),
    sizeOf: (box) => s.editor.sizeText(box),
    detailOf: (box) => (s.editor.detailText ?? s.editor.sizeText)(box),
    words: s.say,
    onSelect: (id, guess, extend) => selectRow(s, id, guess, extend),
    onHover: (id, guess) => hoverRow(s, id, guess),
    onDelete: (id, guess) => deleteRow(s, id, guess),
    onPresent: (classId) => toggleAbsent(s, classId),
    onDuplicate: (id) => s.editor.duplicate(id),
    onFlag: (id, name, on) => s.editor.setFlag(id, name, on),
    onVisibility: (hidden, isolated, guesses) => rowsVisibility(s, hidden, isolated, guesses),
    onHideAll: (on) => hideAll(s, on),
    onDeleteAll: () => removeAllBoxes(s),
    extra: s.tracks?.element ?? null,
  });
  s.draw.save.addEventListener("click", () => s.retryLast?.());  // the sign of a failed save retries it
  s.auto = s.q("#label-advance");
  s.auto.checked = s.autoAdvance;
  s.auto.addEventListener("change", () => {
    s.autoAdvance = s.auto.checked;
    writeSetting(AUTO_KEY, s.autoAdvance ? "on" : "off");
  });
  s.tabs = createLabelTabs({
    tabs: [
      { id: "classes", label: "ui.label.classes", panel: s.q("#label-panel-classes") },
      { id: "shapes", label: () => s.say("ui.boxes.shapes.tab"), panel: s.shapes.element, count: () => s.shapes.total() },
      { id: "info", label: "ui.label.tab.info", panel: s.info.element },
      notesTab(s),
    ],
    initial: readSetting(`${TAB_KEY}.${s.project.id}`, "classes"),  // each project keeps its own tab
    onChange: (id) => writeSetting(`${TAB_KEY}.${s.project.id}`, id),
  });
  s.q("#label-panel-info").remove();
  s.panelReady = true;
  s.q("#label-tabs").append(s.tabs.element);
  s.picker = createClassPicker({
    classes: s.classes,
    counts: s.summary.per_class,
    currentId: s.currentId,
    words: s.say,
    hint: "ui.picker.count_hint",
    createHint: "ui.boxes.picker.create_hint",
    describe: (item, count, place) => [s.say("ui.boxes.class.draw", { name: item.name }), t("ui.picker.images", { count }), place < 9 ? t("ui.label.class.key", { key: place + 1 }) : null].filter(Boolean).join(", "),
    onPick: (item) => chooseClass(s, item),
    onEscape: () => s.canvas.element.focus({ preventScroll: true }),  // the keys go back to the image
    onCreate: (name) => createClass(s, name),
    onAbsent: (item) => toggleAbsent(s, item.id),
  });
  s.q("#label-picker-host").append(s.picker.element);
  s.draw.setPicker(s.picker.element, s.q("#label-picker-host"));
  s.progress.update(s.summary);
}

/**
 * Give the words of a shape of the image on screen, for the notes about it.
 * @param {Object} s - the state of the screen (`editor`).
 * @param {string} id - the shape id.
 * @returns {string|null} the class and the place in the Shapes list ("Car #2"), or null when the shape is gone.
 */
function shapeWords(s, id) {
  const boxes = s.editor.boxes();
  const index = boxes.findIndex((item) => item.id === id);
  return index < 0 ? null : t("ui.notes.shape_name", { name: s.byId.get(boxes[index].class_id)?.name ?? "", n: index + 1 });
}

/**
 * Build the buttons the bottom bar of the box screen adds: the fill, the errors, the more menu and Mark complete.
 * @param {Object} s - the state of the screen (`createState`).
 */
export function buildBar(s) {
  s.redo = s.q("#label-redo");
  // one copy control: "Copy previous" (`box-copy.js`) and its arrow, choose what to copy (`box-copy-pick.js`)
  const copy = el("div", { class: "copy-split", id: "label-copy-split" });
  copy.append(buildCopyButton(s), buildCopyPick(s));
  s.redo.after(copy);
  s.fillButton = el("button", { type: "button", class: "btn btn-ghost label-fill", id: "label-fill" }, icon("layers"), el("span"), el("span", { class: "label-fill-value", "aria-hidden": "true" }));
  s.q("#label-fit").after(s.fillButton);
  s.fillButton.after(s.errorLayer.button);
  s.q(".label-toolbar").after(s.errorLayer.summary);
  s.completeButton = el(
    "button",
    { type: "button", class: "btn btn-secondary label-complete", id: "label-complete" },
    icon("complete"),
    el("span", { class: "label-long" }),
    el("span", { class: "label-short" }),
  );
  s.q("#label-clear").after(s.completeButton);  // deleting every box is in the head of the Shapes tab
  anchorToasts(s.q(".label-toolbar"), s.signal, s.q(".label-classes"));
  s.q(".label-toolbar").addEventListener("click", (event) => keysBackToImage(s, event), { signal: s.signal });
  s.q(".label-toolbar").after(s.threshold.element);
}

/**
 * Build the Task and Job selects of the header.
 * @param {Object} s - the state of the screen (`createState`).
 */
export function buildScope(s) {
  s.scopeBar = createScopeBar({ projectId: s.project.id, type: s.project.type, onChange: (next) => scopeChanged(s, next) });
  s.scopeBar.setTasks(s.tasks);
  s.scopeBar.set(s.scope ?? WHOLE);
}

/**
 * Wire the buttons of the bar to what they do.
 * @param {Object} s - the state of the screen (`createState`).
 */
export function wireButtons(s) {
  s.q("#label-prev").addEventListener("click", () => s.queue.move(-1));
  s.q("#label-next").addEventListener("click", () => s.queue.move(1));
  wireGoto(s.q, s.queue);
  s.q("#label-zoom-in").addEventListener("click", () => s.canvas.zoomBy(1));
  s.q("#label-zoom-out").addEventListener("click", () => s.canvas.zoomBy(-1));
  s.q("#label-fit").addEventListener("click", () => s.canvas.fit());
  s.q("#label-undo").addEventListener("click", () => travel(s, true));
  s.redo.addEventListener("click", () => travel(s, false));
  s.q("#label-clear").addEventListener("click", () => deleteSelection(s));
  s.fillButton.addEventListener("click", () => cycleFill(s));
  s.completeButton.addEventListener("click", () => toggleComplete(s));
}

/**
 * Write the name of the image area and the line that tells its keys to a screen reader.
 * @param {Object} s - the state of the screen (`createState`).
 */
function paintCanvasName(s) {
  s.canvas.element.setAttribute("aria-label", s.say("ui.boxes.canvas"));
  paintCanvasKeys(s);
}

/**
 * Write every text again after the language changed.
 * @param {Object} s - the state of the screen (`createState`).
 */
export function paintLanguage(s) {
  paintCanvasName(s);
  paintScope(s);
  s.progress.refresh();
  s.filters.refresh();
  s.reviewFilter.refresh();
  s.threshold.refresh();
  s.picker.refresh();
  s.queue.refresh();
  s.rail.refresh();
  s.draw.refresh();
  s.tabs.refresh();
  s.tune.refresh();
  s.shapes.refresh();
  s.info.refresh();
  s.errorLayer.retext();
  s.editor.refresh?.();
  s.learn.refreshTexts();
  paintButtons(s);
  paintQueue(s);
  paintZoom(s, s.canvas.zoom());
  paintSave(s, s.q("#label-save").dataset.state ?? "saved");
  s.review.redraw();
  paintStrip(s);
  paintWhich(s);
  paintCheck(s);
  paintGeometryWords(s);
  paintIssuesFilter(s);
  s.goal.refresh();
  s.notes.refresh();
  s.frames?.refresh();
  announce(s, "");  // a sentence of the other language is not read again
  if (!s.q("#label-note").hidden && s.q("#label-note").dataset.kind === HELP_NOTE) {
    paintHelp(s);
  }
}

/**
 * Show the screen: the live region, the first tool, the first paint and the first list.
 * @param {Object} s - the state of the screen (`createState`).
 */
export async function finishMount(s) {
  s.q("#label-current").after(el("p", { class: "sr-only", id: "label-live", role: "status", "aria-live": "polite" }));
  s.q("#label-app").hidden = false;
  document.body.dataset.workspace = "label";
  s.signal.addEventListener("abort", () => delete document.body.dataset.workspace, { once: true });
  setQueueOpen(s, s.queueOpen);
  setTool(s, s.firstTool);
  paintScope(s);
  paintButtons(s);
  paintZoom(s, 1);
  paintSave(s, "saved");
  readSteps(s);
  // a version applied while the tab was away is offered with Show when the person comes back, and what another tab
  // saved on the image on screen is drawn
  document.addEventListener("visibilitychange", () => document.visibilityState === "visible" && (refreshSummary(s), readNewClasses(s), readCurrentAgain(s)), { signal: s.signal });
  await s.queue.reload(s.filter, askedImage(s.asked));  // Open in Label of the image viewer of Data: that image
  s.firstLoad = false;
  paintQueue(s);
}
