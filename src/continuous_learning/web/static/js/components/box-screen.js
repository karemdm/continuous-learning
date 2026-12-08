/**
 * The Label screen of an annotation type whose label is a set of boxes (detection), in the same workspace as
 * classification (docs/UX.md 4.1, design of issue #202): header strip, collapsible queue, tool rail, the image with
 * its boxes, the bottom bar and the right panel with the Classes, Shapes and Info tabs.
 *
 * The rail lists only the tools of the type: Select and move (V), Box (B) and Pan (hold Space), then the queue and
 * the image adjustments. A new box takes the current class (the one highlighted in the Classes tab; keys 1 to 9 or
 * the search set it, and also change the class of the selected box). Everything works with the keyboard alone:
 * Enter accepts the selected suggested box (as its button says), and with nothing to answer and the Box tool it adds
 * a box in the middle of the view (`box-keys.js`); the arrows move the selected box (Shift: 10 px),
 * Ctrl and the arrows resize it, Tab walks the boxes, Delete removes (a suggested box: rejects it), Ctrl+Z and
 * Ctrl+Shift+Z undo and redo, Esc cancels. Overlapping boxes can always be reached: the smallest one under the
 * pointer takes a click, a repeated click goes to the next one, and the Shapes tab lists every box and suggestion
 * with its eye (issue #627). O cycles the fill (0, 20, 35, 70, 100 %), holding H hides the boxes and T goes to the next type.
 *
 * Negatives are explicit (family contract 2.4): "Mark complete" (Ctrl+Enter) says every object of the image is
 * drawn, so the rest is background; N marks the current class "not here"; an image with no boxes offers "Nothing
 * to find here" (complete with no boxes, one click, undoable). An image whose suggested boxes wait for an answer is
 * not marked complete: a message asks to answer them first. Without them a missing box is unknown. The image
 * state is shown with an icon and a word: Unknown, Has boxes, Complete.
 * Changes are drawn at once and saved in the background (`box-session.js`).
 * @module components/box-screen
 */

import { api, canRetry, errorText } from "../shell/api.js";
import { sectionHref, setCurrentProject } from "../shell/current-project.js";
import { openDialog } from "../shell/dialog.js";
import { el } from "../shell/dom.js";
import { formatNumber } from "../shell/format.js";
import { isTypingTarget, registerScopedHotkeys } from "../shell/hotkeys.js";
import { t } from "../shell/i18n.js";
import { icon } from "../shell/icons.js";
import { ALL, takeRequestedReview, withClassIds } from "../shell/image-filter.js";
import { readSetting, writeSetting } from "../shell/store.js";
import { anchorToasts, dismissToastGroups, showToast } from "../shell/toast.js";
import { BOX_TYPES, SHAPE_TYPES, chooseType, typePath } from "../shell/types.js";
import { createBoxEditor, nextOpacity } from "./box-editor.js";
import { openBoxBatch } from "./box-batch.js";
import { completeBlocker, enterAction } from "./box-keys.js";
import { createErrorLayer } from "./box-error-layer.js";
import { createBoxReview } from "./box-review.js";
import { createBoxThreshold } from "./box-threshold.js";
import { KIND_WORDS, createMaskReview } from "./shapes/mask-review.js";
import { SIZE_MAX, SIZE_MIN, SLIDER_STEPS, sizeOfSlider, sliderOfSize } from "./shapes/mask-pixels.js";
import { createMaskThreshold } from "./shapes/mask-threshold.js";
import { createBoxSession } from "./box-session.js";
import { classSwatch } from "./class-chip.js";
import { createClassPicker } from "./class-picker.js";
import { createDrawMode } from "./draw-mode.js";
import { createFilterBar } from "./filter-bar.js";
import { createImageTune } from "./image-tune.js";
import { createLabelCanvas } from "./label-canvas.js";
import { createLabelInfo } from "./label-info.js";
import { createLabelProgress } from "./label-progress.js";
import { createLabelQueue } from "./label-queue.js";
import { SEGMENTS, createReviewFilter } from "./review-filter.js";
import { createScopeStrip, formatScope, parseScope, readProjectSummary, readScopeSummary, scopeExists, showLabelError } from "./label-scope.js";
import { createLabelTabs } from "./label-tabs.js";
import { createMenu } from "./menu.js";
import { suggestionChip } from "./provenance-chip.js";
import { TOOLS, createToolRail } from "./label-tools.js";
import { WHOLE, createScopeBar, scopeQuery } from "./scope-bar.js";
import { readScope } from "./label-screen.js";
import { emptyList } from "./review-empty.js";
import { createShapeList } from "./shape-list.js";
import { wordsFor } from "./shape-words.js";
import { createPolygonEditor } from "./shapes/polygon-editor.js";
import { askConsent, createLearnPanel } from "./learn-panel.js";

/** The name the consent of the weights gives to each click-to-segment network (SAM 2.1 when the component is not here). */
const SAM_NAMES = { mobilesam: "MobileSAM", samhq: "SAM-HQ" };

const DEFAULT_TOOL = "box";  // a drag draws a box from the first image on: moving and selecting are the V tool
const QUEUE_KEY = "label_queue";
/** The order of To label and Suggestions to review, remembered per project and type (as in classification). */
const ORDER_KEY = "label_order";
const TAB_KEY = "label_box_tab";
/** The queue tab (To label, Suggestions to review, Labeled) the person was on, remembered per project and type. */
const SEGMENT_KEY = "label_segment";
const QUEUE_OPEN_FROM = "(min-width: 1600px)";
const SUMMARY_DELAY_MS = 600;
const PRELOAD_AHEAD = 2;
const DIGIT = /^(Digit|Numpad)([1-9])$/;
const ARROWS = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] };
const BIG_STEP = 10;
/** The save of a segmentation type starts this long after the last change (a brush stroke, issue #226). */
const MASK_SAVE_DELAY_MS = 800;
/** The characters that size the brush (`{` and `}` are the same keys with Shift on a US keyboard). */
const BRACKETS = new Set(["[", "]", "{", "}"]);
/** A phone screen, where the first pick of the brush says that a bigger screen is easier. */
const PHONE = "(max-width: 767px)";
/** The group of the hints of the draw mode: a newer one replaces the one on screen. */
const DRAW_HINT = "draw-hint";
/** The title of the empty state of a list that is not To label. */
const EMPTY_TITLES = { review: "ui.boxes.empty.title.review", labeled: "ui.boxes.empty.title.labeled", status: "ui.boxes.empty.title.status" };
const HOLD_MS = 350;  // H held longer than this only peeks; a shorter tap toggles
const AUTO_KEY = "label_auto_advance";
const UNDO_TOAST_MS = 5000;
/** The toasts that offer Undo replace each other: a run of images marked complete leaves one toast, not a stack over the image. */
const UNDO_GROUP = "box-undo";
const HELP_NOTE = "help";  // `data-kind` of the note that says once per project what complete images are for
const CHECK_NOTE = "check";  // `data-kind` of the line under the strip that explains a flagged box
const IMAGE_TOAST_GROUPS = ["review-answer", "review-notice", "complete-pending"];  // toasts that belong to the image they were raised on

/**
 * Tell whether an image counts as labeled in a type of boxes: it has a box, the complete mark or a class marked
 * absent (the rule of the server).
 * @param {{boxes: Object[], complete: boolean, absent: string[]}} state - the state of the image.
 * @returns {boolean} true when it is labeled.
 */
function isLabeled(state) {
  return state.boxes.length > 0 || state.complete || state.absent.length > 0;
}

/**
 * Pick the queue tab the screen opens on: the one the person was on when it still has images, else the first that has
 * some (To label, then Suggestions to review, then Labeled).
 * @param {string|null} saved - the tab remembered (null when none).
 * @param {Object|null} counts - the counts of the review (`to_label`, `to_review`, `labeled`), or null when unknown.
 * @returns {"to_label"|"review"|"labeled"} the tab.
 */
export function startSegment(saved, counts) {
  if (!counts) {
    return SEGMENTS.includes(saved) ? saved : "to_label";
  }
  const size = { to_label: counts.to_label, review: counts.to_review, labeled: counts.labeled };
  if (SEGMENTS.includes(saved) && (size[saved] ?? 0) > 0) {
    return saved;
  }
  return counts.to_label === 0 ? (counts.to_review > 0 ? "review" : "labeled") : "to_label";
}

/**
 * Mount the Label screen of a box type.
 * @param {HTMLElement} root - the page (the cloned `view-label` template).
 * @param {Object} project - the project with `type`, `typeList` and `classes` of that type (see `withTypes`).
 * @param {AbortSignal} signal - aborted when the person leaves the page.
 * @param {{task: number, job: number|null}|null} scope - label only the images of this task or job.
 * @param {Function} restart - draws the page again (after the type changed).
 * @returns {Promise<void>} resolves when the first image is shown (or the empty state).
 */
export async function mountBoxes(root, project, signal, scope, restart) {
  const q = (selector) => root.querySelector(selector);
  const classes = project.classes;
  const byId = new Map(classes.map((item) => [item.id, item]));
  const base = typePath(project.id, project.type);
  const shaped = SHAPE_TYPES.has(project.type);  // polygons and masks (issue #225): the polygon editor, the same screen
  const firstTool = shaped ? "polygon" : DEFAULT_TOOL;
  const say = wordsFor(shaped);
  const scopeMemory = `label_scope_${project.id}`;
  let tasks = [];
  try {
    tasks = (await api(`/api/projects/${project.id}/tasks?type=${encodeURIComponent(project.type)}`, { quiet: true })).tasks;
  } catch (error) {
    /* no tasks: the screen works on the whole project */
  }
  if (scope === null) {
    const saved = parseScope(readSetting(scopeMemory));
    if (saved !== null && (await scopeExists(project.id, project.type, saved, tasks))) {
      window.location.replace(sectionHref("label", saved.task, saved.job));
      return;
    }
  } else {
    writeSetting(scopeMemory, formatScope(scope));
  }
  if (signal.aborted) {
    return;
  }
  q("#label-loading").hidden = true;

  /**
   * Show a sentence and a link instead of the screen.
   * @param {string} textKey - the text.
   * @param {string} linkKey - the text of the link.
   * @param {string} href - where the link goes.
   */
  function showEmpty(textKey, linkKey, href) {
    q("#label-empty-text").textContent = t(textKey);
    q("#label-empty-link").textContent = t(linkKey);
    q("#label-empty-link").setAttribute("href", href);
    q("#label-empty").hidden = false;
  }

  /**
   * Read the numbers of the scope (job or task) or of the whole project.
   * @returns {Promise<Object>} the summary.
   */
  function readSummary() {
    return scope ? readScopeSummary(project.id, project.type, scope) : readProjectSummary(base);
  }

  let scopeInfo = null;
  let summary;
  try {
    if (scope) {
      scopeInfo = await readScope(project.id, project.type, scope);
    }
    summary = await readSummary();
  } catch (error) {
    showLabelError(root, errorText(error), project.id, scope !== null);
    return;
  }
  if (signal.aborted) {
    return;
  }
  if (classes.length === 0) {
    showEmpty("ui.label.no_classes", "ui.label.go_project", sectionHref("settings"));
    return;
  }
  if (summary.total_images === 0) {
    showEmpty("ui.label.no_images", "ui.label.go_data", sectionHref("data"));
    return;
  }

  const fillKey = shaped ? `shape_fill_${project.id}` : `box_fill_${project.id}`;
  const asked = takeRequestedReview(project.id);  // "Review these in Label" of Data, or an Overview count
  let includeHeld = Boolean(asked?.includeReference);
  const orderKey = `${ORDER_KEY}.${project.id}.${project.type}`;
  let order = readSetting(orderKey, "default") === "useful" ? "useful" : "default";
  let classIds = [];

  /**
   * Read the three buckets of the scope (to label, to review, labeled), the states and the suggestions per level.
   * @returns {Promise<Object|null>} the `suggestions` block of the summary, or null when it could not be read.
   */
  async function readReview() {
    const query = new URLSearchParams(scope ? scopeQuery(scope) : {});
    for (const id of classIds) {
      query.append("class_id", id);
    }
    if (includeHeld) {
      query.set("include_reference", "true");
    }
    try {
      const out = await api(`${base}/labels/summary?${query}`, { quiet: true });
      return { ...out.suggestions, status: out.status };
    } catch (error) {
      return null;
    }
  }

  /**
   * Build the filter of a segment of the review (the segments add up to every image of the scope).
   * @param {"to_label"|"review"|"labeled"} segment - the segment.
   * @param {string|null} [level] - the level of "Suggestions to review", or null for all.
   * @param {string|null} [status] - under "Labeled": one state of the images, or null for all.
   * @returns {Object} the filter of the queue.
   */
  function segmentFilter(segment, level = null, status = null) {
    if (segment === "labeled" && status) {
      return { kind: "status", classIds, status: [status], includeReference: includeHeld };
    }
    return { kind: segment, classIds, level, includeReference: includeHeld, order };
  }

  let counts = await readReview();
  if (signal.aborted) {
    return;
  }
  const segmentKey = `${SEGMENT_KEY}.${project.id}.${project.type}`;
  let filter = asked
    ? segmentFilter(asked.segment, asked.level ?? null)
    : segmentFilter(startSegment(readSetting(segmentKey), counts));
  /** The version whose suggestions the list on screen shows; a newer one is offered with Show, never swapped in. */
  let loadedModel = counts?.model ?? null;
  let currentId = classes[0].id;
  let selectedId = null;
  let fill = Number(readSetting(fillKey, shaped ? "20" : "0")) || 0;  // a polygon reads by its fill, a box by its outline
  let retryLast = null;
  let summaryTimer = null;
  let likelyInScope = { boxes: 0, images: 0 };
  let toolBeforeSpace = null;
  let hideKey = null;  // the H key while it is down: `{was, at}` (whether the shapes were hidden, and when)
  let autoAdvance = readSetting(AUTO_KEY, "on") !== "off";
  let markedId = null;  // the image marked complete just before the next one opened: Undo goes back to it when the one on screen has nothing to undo
  const helpKey = `box_help_${project.id}`;
  const hintKey = `box_hint_${project.id}`;

  const progress = createLabelProgress({ classes, legend: false });
  q("#label-progress").append(progress.element);
  const filters = createFilterBar({
    projectId: project.id,
    type: project.type,
    classes,
    kinds: false,
    onChange: (next) => {
      filter = next;
      classIds = next.classIds ?? [];
      if (!SEGMENTS.includes(filter.kind) && filter.kind !== "status") {
        reviewFilter.set({ segment: null, level: null });
      }
      queue.reload(filter);
      refreshSummary();  // the counts of the segments are of the classes chosen
    },
  });
  filters.set(filter);
  q("#label-filters").append(filters.element);
  const reviewFilter = createReviewFilter({
    boxes: true,
    ordering: true,
    onChange: applyReview,
    onShow: showNewer,
    onEverything: () => {
      filter = withClassIds(ALL, classIds);
      reviewFilter.set({ segment: null, level: null });
      filters.set(filter);
      queue.reload(filter);
    },
  });
  reviewFilter.set({ segment: filter.kind === "status" ? "labeled" : filter.kind, level: filter.level ?? null, status: filter.status?.[0] ?? null, includeReference: includeHeld, order });
  reviewFilter.setCounts(counts, loadedModel);
  q("#label-layout").before(reviewFilter.element);
  const wide = window.matchMedia("(min-width: 1100px)");

  /**
   * Show the images of a segment of the review (the person changed the segment, the level, the state or the toggle).
   * @param {{segment: string|null, level: string|null, status: string|null, includeReference: boolean}} state - the
   *   review filter.
   */
  function applyReview(state) {
    const held = state.includeReference !== includeHeld;
    includeHeld = state.includeReference;
    if (state.order !== order) {
      order = state.order;
      writeSetting(orderKey, order);
    }
    filter = state.segment === null ? withClassIds(ALL, classIds) : segmentFilter(state.segment, state.level, state.status);
    if (state.segment !== null) {
      writeSetting(segmentKey, state.segment);  // "Show everything" is not a tab: the last tab stays remembered
    }
    filters.set(filter);
    queue.reload(filter);
    if (held) {
      refreshSummary();
    }
  }

  let firstLoad = true;  // until the first list is in: the image area shows a quiet placeholder, not the empty state
  let brushHinted = false;
  let editor = null;  // set right below; the canvas may report its zoom before
  let draw = null;  // Draw mode, made once the stage has its parts
  const canvas = createLabelCanvas({
    onZoom: paintZoom,
    onSwipe: (step) => { if (!draw.isOpen()) { queue.move(step); } },  // a slip of the finger never changes the image while drawing
    onDoubleTap: () => !draw.isOpen() && draw.open(),
  });
  canvas.element.tabIndex = 0;
  canvas.element.setAttribute("aria-label", say("ui.boxes.canvas"));
  q("#label-canvas").append(canvas.element);
  const maskAt = (imageId, id) => `${base}/labels/${encodeURIComponent(imageId)}/masks/${encodeURIComponent(id)}.png`;
  const session = createBoxSession({
    projectId: project.id,
    type: project.type,
    shapes: shaped,
    onSave: paintSave,
    onSaved: saved,
    onConflict: askConflict,
    // a painted mask sends its PNG, at the size of the image; the save waits a little longer after a stroke
    maskPng: (imageId, item, before) => editor.maskPng(item, before, maskAt(imageId, item.id)),
    delay: shaped ? MASK_SAVE_DELAY_MS : undefined,
  });
  editor = shaped ? createPolygonEditor({
    host: canvas.layer("labels"),
    onCommit: (boxes, kind) => changed(boxes, kind),
    onSelect: (id) => { selectedId = id; paintShapes(); paintCurrent(); },
    onHover: (id) => shapes.setHover(id),
    currentClass: () => byId.get(currentId) ?? null,
    classOf: (id) => byId.get(id),
    digitOf: (id) => { const place = classes.findIndex((item) => item.id === id); return place >= 0 && place < 9 ? place + 1 : null; },
    maskUrl: (id) => maskAt(queue.current()?.id ?? "", id),
    announce: (text) => announce(text),
    segment: segmentService(),
    hasRegion: () => review.list().some((item) => item.kind === "region"),
    useRegion: () => useRegionSuggestion(),
    onNextReady: (on) => paintNextReady(on),
  }) : createBoxEditor({
    host: canvas.layer("labels"),
    onCommit: (boxes, kind) => changed(boxes, kind),
    onSelect: (id) => { selectedId = id; paintShapes(); paintCurrent(); },
    onHover: (id) => shapes.setHover(id),
    currentClass: () => byId.get(currentId) ?? null,
    classOf: (id) => byId.get(id),
    digitOf: (id) => { const place = classes.findIndex((item) => item.id === id); return place >= 0 && place < 9 ? place + 1 : null; },
    suggestionAt: (point) => review.hasAt(point),  // with the Box tool a click on a suggestion selects it (issue #646)
    pickSuggestion: (point) => review.pickAt(point),
  });
  editor.setFill(fill);
  if (shaped) {
    q("#label-canvas").append(editor.hud);
    q("#label-work").before(editor.options);
    // Add or Cut picked with another tool on takes the polygon tool, as M does
    editor.options.addEventListener("click", (event) => {
      if (event.target.closest(".poly-mode") && editor.tool() !== "polygon") {
        setTool("polygon");
      }
    }, { signal });
  }
  const threshold = (shaped ? createMaskThreshold : createBoxThreshold)({
    projectId: project.id,
    onChange: (value) => { review.setThreshold(value); paintCurrent(); },
    onAcceptAll: () => acceptAll(),
    onBatch: () => openBatch(),
    onLevels: (levels) => { review.setLevels(levels); paintCurrent(); },
  });
  let scopeScored = false;  // the version that suggested gives real scores, as the summary of the scope says (masks)
  let appliedThreshold = 0;  // the cutoff the review of masks applies now (the steps come from the scope)
  let answeredFor = null;  // the image whose suggestions were all answered: the bar of the threshold keeps its place on it
  const errorLayer = createErrorLayer({
    host: canvas.layer("errors"),
    base: typePath(project.id, project.type),
    imageId: () => queue.current()?.id ?? null,
    onChange: () => undefined,
  });
  let panelReady = false;  // the Shapes tab is made below the review, which may draw before it
  const review = (shaped ? createMaskReview : createBoxReview)({
    levels: shaped ? threshold.levels() : undefined,  // the levels the person kept for this project (they filter only with real scores)
    host: canvas.layer("suggestions"),
    projectId: project.id,
    type: project.type,
    session,
    classOf: (id) => byId.get(id),
    imageId: () => queue.current()?.id ?? null,
    onChange: () => { paintCurrent(); paintThreshold(); editor.refreshSegment?.(); if (panelReady) { paintShapes(); } },
    onSaved: reviewSaved,
    onChanged: (model) => {
      if (model !== null && model !== loadedModel) {
        reviewFilter.setNewer(model);
      }
    },
    announce: (text) => announce(text),
    onPick: () => { if (editor.selected()) { editor.select(null); } },  // the strip and Delete go to the suggestion
    onHover: (id) => shapes.setHover(id, true),
  });

  let queueOpen = (readSetting(QUEUE_KEY) ?? (window.matchMedia(QUEUE_OPEN_FROM).matches ? "open" : "closed")) === "open";
  const rail = createToolRail({
    items: [
      { id: "queue", icon: "queue", label: "ui.label.queue.show", caption: "ui.label.queue.caption", pressed: queueOpen, onClick: () => setQueueOpen(!queueOpen) },
      ...(TOOLS[project.type] ?? []).map((tool) => ({ ...tool, pressed: tool.id === firstTool, onClick: () => setTool(tool.id) })),
      { id: "tune", icon: "sliders", label: "ui.label.tune.open", caption: "ui.label.tune.caption", onClick: () => tune.toggle() },
    ],
  });
  q("#label-rail").append(rail.element);
  const tune = createImageTune({
    projectId: project.id,
    onChange: (values) => { canvas.setTune(values); rail.setMarked("tune", values !== null); },
    onToggle: (open) => rail.setPressed("tune", open),
  });
  q("#label-work").append(tune.element, tune.badge);
  let toolBeforeDraw = firstTool;
  draw = createDrawMode({
    words: say,
    stage: q(".label-stage"),
    work: q("#label-work"),
    signal,
    tools: (TOOLS[project.type] ?? []).map((tool) => tool.id),
    onOpen: () => {
      toolBeforeDraw = editor.tool();
      setTool(firstTool);
      if (draw.hint()) {
        showToast(say("ui.draw.two_taps"), { timeout: UNDO_TOAST_MS, group: DRAW_HINT });
      }
    },
    onClose: () => { setTool(toolBeforeDraw); editor.setPeek(false); },
    onTool: (tool) => setTool(tool),
    onUndo: () => travel(true),
    onComplete: () => toggleComplete(true),
    onPeek: (on) => editor.setPeek(on),
    onDuplicate: () => { const box = editor.selected(); if (box) { editor.duplicate(box.id); } },
    onDelete: () => deleteSelection(),
    moreItems: () => [
      { label: t("ui.draw.previous"), icon: "back", disabled: queue.index() <= 0, onSelect: () => queue.move(-1) },
      { label: t("ui.draw.next"), icon: "open", disabled: queue.index() < 0 || queue.index() >= queue.state().total - 1, onSelect: () => queue.move(1) },
      ...(shaped && editor.brush.active() ? [{ label: t("ui.brush.holes"), icon: "brush", onSelect: () => editor.brush.fillHoles() }] : []),
      { label: say("ui.boxes.redo"), icon: "redo", disabled: redo.disabled, onSelect: () => travel(false) },
      { label: say("ui.boxes.delete_all", { count: formatNumber(editor.boxes().length) }), icon: "trash", disabled: editor.boxes().length === 0, onSelect: () => removeAllBoxes() },
    ],
  });
  const queue = createLabelQueue({ projectId: project.id, signal, classes, scope: { type: project.type, ...(scope ? scopeQuery(scope) : {}) }, onSelect: showImage, onChange: paintQueue });
  q("#label-queue").append(queue.element);
  errorLayer.setModel(loadedModel);  // after the queue: the layer asks which image is on screen as it opens
  const info = createLabelInfo({ onForget: (classId) => forgetRejected(classId) });
  const learn = createLearnPanel({
    projectId: project.id,
    type: project.type,
    fold: true,
    autoLearn: true,
    toTrain: BOX_TYPES.has(project.type),  // boxes learn in Models > Train, as in Data
    signal,
    onLearned: () => refreshSummary(),  // a new version is offered with Show (see `checkVersion`), never swapped in
  });
  q("#label-learn").append(learn.button);
  q("#label-auto").append(learn.autoBar);  // fold + autoLearn always draw the bar
  q("#label-learn-card").append(learn.card);
  const shapes = createShapeList({
    classOf: (id) => byId.get(id),
    describe: (box, guess) => (guess ? review.describeOne(box.id) : editor.describe(box)),
    sizeOf: (box) => editor.sizeText(box),
    words: say,
    onSelect: (id, guess) => { selectShape(id, guess); canvas.element.focus({ preventScroll: true }); },
    onHover: (id, guess) => { editor.setHover(guess ? null : id); review.setHover(guess ? id : null); },
    onDelete: (id, guess) => { if (guess) { rejectSuggestion(id); } else { editor.deleteBox(id); } },
    onPresent: (classId) => toggleAbsent(classId),
    onDuplicate: (id) => editor.duplicate(id),
    onVisibility: (hidden, isolated, guesses) => { editor?.setVisibility(hidden, isolated); review?.setHidden(guesses, isolated); },
    onHideAll: (on) => { editor?.setPeek(on); review?.setPeek(on); errorLayer.setPeek(on); },
  });
  draw.save.addEventListener("click", () => retryLast?.());  // the sign of a failed save retries it
  const auto = q("#label-advance");
  auto.checked = autoAdvance;
  auto.addEventListener("change", () => {
    autoAdvance = auto.checked;
    writeSetting(AUTO_KEY, autoAdvance ? "on" : "off");
  });
  const tabs = createLabelTabs({
    tabs: [
      { id: "classes", label: "ui.label.classes", panel: q("#label-panel-classes") },
      { id: "shapes", label: "ui.boxes.shapes.tab", panel: shapes.element, count: () => shapes.total() },
      { id: "info", label: "ui.label.tab.info", panel: info.element },
    ],
    initial: readSetting(TAB_KEY, "classes"),
    onChange: (id) => writeSetting(TAB_KEY, id),
  });
  q("#label-panel-info").remove();
  panelReady = true;
  q("#label-tabs").append(tabs.element);
  const picker = createClassPicker({
    classes,
    counts: summary.per_class,
    currentId,
    describe: (item, count, place) => [say("ui.boxes.class.draw", { name: item.name }), t("ui.picker.images", { count }), place < 9 ? t("ui.label.class.key", { key: place + 1 }) : null].filter(Boolean).join(", "),
    onPick: (item) => chooseClass(item),
    onCreate: createClass,
  });
  q("#label-picker-host").append(picker.element);
  draw.setPicker(picker.element, q("#label-picker-host"));
  progress.update(summary);

  // the bottom bar: Redo after Undo, the fill of the boxes, and "Delete box" instead of "Remove label"
  const redo = el("button", { type: "button", class: "btn btn-secondary", id: "label-redo", disabled: true }, icon("redo"), el("span", { "data-text": "ui.boxes.redo" }));
  q("#label-undo").after(redo);
  const fillButton = el("button", { type: "button", class: "btn btn-ghost label-fill", id: "label-fill" }, icon("layers"), el("span"));
  q("#label-fit").after(fillButton);
  fillButton.after(errorLayer.button);
  q(".label-toolbar").after(errorLayer.summary);
  // "Delete box" removes the selected box; removing every box of the image is a different blast radius, so it
  // lives in the "more" menu, written out with its count and undoable from a toast
  const moreMenu = createMenu({
    label: say("ui.boxes.more"),
    items: [{ label: say("ui.boxes.delete_all", { count: 0 }), icon: "trash", danger: true, onSelect: () => removeAllBoxes() }],
  });
  moreMenu.classList.add("label-more");
  q("#label-clear").after(moreMenu);
  const completeButton = el(
    "button",
    { type: "button", class: "btn btn-secondary label-complete", id: "label-complete", "aria-pressed": "false" },
    icon("check"),
    el("span", { class: "label-full" }),
    el("span", { class: "label-short" }),
  );
  moreMenu.after(completeButton);
  anchorToasts(q(".label-toolbar"), signal);
  q(".label-toolbar").after(threshold.element);
  wide.addEventListener("change", () => placeActions());

  /**
   * Write the texts of the buttons this screen adds or renames.
   */
  function paintButtons() {
    redo.querySelector("span").textContent = say("ui.boxes.redo");
    redo.title = say("ui.boxes.redo");
    q("#label-clear span").textContent = say("ui.boxes.delete");
    q("#label-clear").title = say("ui.boxes.delete_hint");
    q("#label-clear").setAttribute("aria-label", say("ui.boxes.delete"));
    fillButton.querySelector("span").textContent = `${formatNumber(fill)}%`;
    fillButton.setAttribute("aria-label", say("ui.boxes.fill", { value: formatNumber(fill) }));
    fillButton.title = say("ui.boxes.fill_hint");
    const count = editor.boxes().length;
    const moreButton = moreMenu.querySelector("button");
    moreButton.disabled = count === 0;
    moreButton.title = say("ui.boxes.more");
    moreButton.setAttribute("aria-label", say("ui.boxes.more"));
    moreMenu.querySelector(".menu-list").setAttribute("aria-label", say("ui.boxes.more"));
    moreMenu.querySelector(".menu-item span").textContent = say("ui.boxes.delete_all", { count: formatNumber(count) });
    const state = currentState();
    const complete = Boolean(state?.complete);
    completeButton.disabled = state === null;
    completeButton.setAttribute("aria-pressed", String(complete));
    completeButton.classList.toggle("btn-primary", !complete);
    completeButton.classList.toggle("btn-secondary", complete);
    completeButton.querySelector(".label-full").textContent = t(complete ? "ui.boxes.complete.undo" : "ui.boxes.complete.mark");
    completeButton.querySelector(".label-short").textContent = say("ui.boxes.complete.short");
    completeButton.title = say("ui.boxes.complete.hint");
  }

  /**
   * Give the state of the image on screen (null before it is read).
   * @returns {Object|null} `{rev, boxes, complete, absent}`.
   */
  function currentState() {
    const image = queue.current();
    return image ? session.state(image.id) : null;
  }

  /**
   * Say what is known about the image: Unknown (nothing marked), Has boxes, or Complete.
   * @param {Object} state - the state of the image.
   * @returns {{key: string, icon: string}} the text key and the icon.
   */
  function imageState(state) {
    if (state.complete) {
      return { key: "ui.boxes.state.complete", icon: "check" };
    }
    return state.boxes.length > 0 ? { key: "ui.boxes.state.boxes", icon: shaped ? "polygon" : "box" } : { key: "ui.boxes.state.unknown", icon: "question" };
  }

  /**
   * Change the marks of the image on screen (complete, absent) as one undoable change, and save it.
   * @param {{complete?: boolean, absent?: string[]}} change - the marks to set.
   * @returns {boolean} true when the image was changed.
   */
  function changeMarks(change) {
    const image = queue.current();
    const state = currentState();
    if (!state) {
      return false;
    }
    const next = { ...state, boxes: editor.boxes(), ...change };
    recount(state, next);
    session.change(image.id, next);
    queue.setBoxes(image.id, { boxes: next.boxes.length, complete: next.complete });
    paintShapes();
    paintCurrent();
    return true;
  }

  /**
   * Mark the image on screen complete, or take the mark off (Ctrl+Enter, the button, "Nothing to find here").
   * @param {boolean} [empty=false] - true for "Nothing to find here" and its Ctrl+Enter shortcut; a toast offers Undo (always when the image was kept to measure).
   */
  function toggleComplete(empty = false) {
    const state = currentState();
    if (!state) {
      return;
    }
    const complete = !state.complete;
    const blocker = completeBlocker(complete, review.tally());
    if (blocker !== null) {
      // a suggestion nobody answered contradicts "nothing else here": answer it first (it stays in To review otherwise)
      showToast(say(`ui.boxes.complete.pending.${blocker}`, { count: review.tally().total }), { kind: "error", plain: true, group: "complete-pending" });
      return;
    }
    const held = queue.current()?.reference;
    const wasHeld = Boolean(held && !held.seen);  // kept to measure, in any list: marking it leaves the measure
    changeMarks({ complete });
    announce(t(complete ? "ui.boxes.complete.done" : "ui.boxes.complete.undone"));
    if (complete) {
      showHelpOnce();
      if (empty || wasHeld) {
        const imageId = queue.current().id;
        showToast(t(wasHeld ? "ui.boxes.complete.done_held" : "ui.boxes.complete.done"), { kind: "ok", plain: true, actionLabel: t("ui.label.undo"), onAction: () => undoOn(imageId), timeout: UNDO_TOAST_MS, group: UNDO_GROUP });
      }
      if (autoAdvance) {
        markedId = queue.current().id;
        queue.move(1);
      }
    }
  }

  /**
   * Give the image whose last change Undo takes back: the one on screen, or else the one marked complete before it.
   * @returns {string|null} the id of the image, or null when there is nothing to undo.
   */
  function undoTarget() {
    const image = queue.current();
    if (image && (session.canUndo(image.id) || review.canUndo(image.id))) {
      return image.id;
    }
    if (markedId !== null && session.canUndo(markedId)) {
      return markedId;
    }
    markedId = null;
    return null;
  }

  /**
   * Delete every box of the image on screen (the "more" menu); a toast offers Undo.
   */
  function removeAllBoxes() {
    const image = queue.current();
    const count = editor.boxes().length;
    if (!image || !editor.deleteAll()) {
      return;
    }
    showToast(say("ui.boxes.delete_all.done", { count }), {
      kind: "ok",
      plain: true,
      actionLabel: t("ui.label.undo"),
      onAction: () => undoOn(image.id),
      timeout: UNDO_TOAST_MS,
      group: UNDO_GROUP,
    });
  }

  /**
   * Undo the last change of an image that may no longer be on screen (the Undo of a toast), and show it.
   * @param {string} imageId - the image.
   */
  function undoOn(imageId) {
    if (queue.current()?.id === imageId) {
      travel(true);
      return;
    }
    const state = session.undo(imageId);
    if (state === null) {
      return;
    }
    queue.setBoxes(imageId, { boxes: state.boxes.length, complete: state.complete });
    const index = queue.indexOfId(imageId);
    if (index !== -1) {
      queue.select(index);  // showImage draws the state kept in the session
    }
    announce(t("ui.label.undo.done"));
  }

  /**
   * Mark a class "not here" on the image on screen, or take the mark off (N for the current class).
   * @param {string} classId - the class.
   */
  function toggleAbsent(classId) {
    const state = currentState();
    const item = byId.get(classId);
    if (!state || !item) {
      return;
    }
    if (!state.absent.includes(classId) && editor.boxes().some((box) => box.class_id === classId)) {
      showToast(say("ui.boxes.absent.has_boxes", { name: item.name }), { kind: "error" });
      return;
    }
    const absent = state.absent.includes(classId) ? state.absent.filter((id) => id !== classId) : [...state.absent, classId];
    changeMarks({ absent });
    announce(t(absent.includes(classId) ? "ui.boxes.absent.done" : "ui.boxes.absent.undone", { name: item.name }));
    if (absent.includes(classId)) {
      showHelpOnce();
    }
  }

  /**
   * Say once per project, under the image, what complete images and "not here" are for.
   */
  function showHelpOnce() {
    if (readSetting(helpKey) === "seen") {
      return;
    }
    writeSetting(helpKey, "seen");
    const note = q("#label-note");
    note.hidden = false;
    note.dataset.kind = HELP_NOTE;
    paintHelp();
  }

  /**
   * Write the sentence of the help note and its button again (also when the language changes).
   */
  function paintHelp() {
    const note = q("#label-note");
    note.replaceChildren(el("span", { text: say("ui.boxes.help") }), el("button", { type: "button", class: "btn btn-secondary", text: t("ui.close"), onclick: () => { note.hidden = true; } }));
  }

  /**
   * Write the saving / saved / error state.
   * @param {"saving"|"saved"|"error"} state - what the writes are doing.
   * @param {Error} [error] - the error, for "error".
   */
  function paintSave(state, error) {
    const holder = q("#label-save");
    holder.dataset.state = state;
    if (state === "error") {
      const text = error?.status === 0 ? t("ui.label.save.offline") : t("ui.label.save.failed", { reason: error ? errorText(error) : "" });
      const gone = error?.code === "project_not_found";
      const action = canRetry(error)
        ? el("button", { type: "button", class: "btn btn-secondary", text: t("ui.retry"), onclick: () => retryLast?.() })
        : gone
          ? el("a", { class: "btn btn-secondary", href: "#/projects", text: t("ui.soon.go_projects"), onclick: () => setCurrentProject(null) })
          : null;
      retryLast = () => session.flush();
      holder.replaceChildren(el("span", { class: "save-icon", "aria-hidden": "true" }, icon("warning")), el("span", { text }), ...(action ? [action] : []));
      draw?.save.replaceChildren(icon("warning"));  // Draw mode has room for the sign only; its top bar is not hidden from the live strip
      draw?.save.setAttribute("data-state", "error");
      return;
    }
    retryLast = null;
    holder.replaceChildren(el("span", { class: "save-icon", "aria-hidden": "true" }, state === "saved" ? icon("check") : null), el("span", { text: t(`ui.label.save.${state}`) }));
    draw?.save.replaceChildren(state === "saved" ? icon("check") : el("span", { class: "draw-saving" }));
    draw?.save.setAttribute("data-state", state);
  }

  /**
   * Show or hide "Next image ready" near the image counter (the encoding of the next image is cached, issue #708).
   * @param {boolean} on - true when it is ready.
   */
  function paintNextReady(on) {
    const mark = q("#label-next-ready");
    mark.hidden = !on;
    mark.replaceChildren(...(on ? [el("span", { class: "label-next-mark", "aria-hidden": "true" }, icon("check")), el("span", { text: t("ui.sam.next_ready") })] : []));
  }

  /**
   * Use the suggested region of the image from click-to-segment: accept it as a label and move to the brush (issue #709).
   */
  function useRegionSuggestion() {
    if (review.acceptRegion()) {
      setTool("brush");
      announce(t("ui.sam.region.done"));
    }
  }

  /**
   * Show the queue count and enable the buttons that depend on the position.
   */
  function paintQueue() {
    const { total, loading } = queue.state();
    const index = queue.index();
    // while the list is being read it is not empty yet: "Loading…" instead of "No image in this list"
    q("#label-work").dataset.loading = String(firstLoad && index < 0);
    q("#label-position").textContent = index < 0 ? t(loading ? "ui.loading" : "ui.label.queue.empty") : t("ui.label.position", { index: formatNumber(index + 1), total: formatNumber(total) });
    draw?.setPosition(q("#label-position").textContent);
    q("#label-prev").disabled = index <= 0;
    q("#label-next").disabled = index < 0 || index >= total - 1;
    q("#label-queue-count").textContent = t("ui.data.count", { count: total });
    reviewFilter.setOrderReady(queue.state().orderReady);
  }

  /**
   * Show the zoom, enable the zoom buttons and keep the lines of the boxes thin.
   * @param {number} zoom - 1 is "fit".
   */
  function paintZoom(zoom) {
    q("#label-zoom").textContent = `${new Intl.NumberFormat(undefined, { maximumFractionDigits: 1 }).format(zoom)}×`;
    q("#label-fit").disabled = zoom === 1;
    q("#label-zoom-out").disabled = zoom === 1;
    editor?.setZoom(zoom);
    review?.setZoom(zoom);
    errorLayer.setZoom(zoom);
  }

  /**
   * Draw the strip over the image (the selected box, or how many boxes there are) and the Info tab.
   */
  function paintCurrent() {
    paintStrip();
    placeActions();
  }

  /**
   * Put "Accept the likely ones in this image" and "Accept the likely..." in the strip of the image from 1100 px (free
   * space at its right), whatever the strip shows, so the bar under the image keeps one height and the image never
   * moves when the selection changes; under the slider on narrower screens (under 1100 px), where the strip has no room.
   */
  function placeActions() {
    const holder = q("#label-current");
    if (wide.matches) {
      holder.append(threshold.actions);
    } else {
      threshold.dock();
    }
  }

  /**
   * Give the one-time hint on how to draw the first boxes of a project (it is gone after the first drawn box).
   * @param {Object|undefined} current - the class a new box gets.
   * @param {boolean} [first=false] - true on an image with no box yet: the short sentence that stays on a narrow strip.
   * @returns {HTMLElement|null} the hint, or null once it was seen.
   */
  function firstBoxHint(current, first = false) {
    if (readSetting(hintKey) === "seen") {
      return null;
    }
    return first ? el("span", { class: "muted current-how current-first", text: say("ui.boxes.hint_first") }) : el("span", { class: "muted current-how", text: say("ui.boxes.hint", { name: current?.name ?? "" }) });
  }

  /**
   * Draw the strip above the image: the state and count, the selected box, the suggested box with its answers, or the
   * image kept to measure.
   */
  function paintStrip() {
    const image = queue.current();
    const holder = q("#label-current");
    holder.dataset.review = "no";  // "yes" while the strip is the one of a suggested box or of an image kept to measure
    const box = editor.selected();
    const item = box ? byId.get(box.class_id) : null;
    holder.classList.toggle("is-labeled", Boolean(item));
    holder.style.setProperty("--c", item ? item.color : "transparent");
    q("#label-clear").disabled = box === null && !review.active();
    q("#label-undo").disabled = !image || undoTarget() === null;
    redo.disabled = !image || !session.canRedo(image.id);
    draw?.setClass(byId.get(currentId) ?? null);
    draw?.update({ canUndo: !q("#label-undo").disabled, complete: Boolean(currentState()?.complete), selected: box !== null });
    const count = shapes.count();
    const held = heldPieces(image);
    paintCheckNote(box || !image || (held && !review.revealed(image.id)) ? null : review.selected());
    if (!image) {
      holder.replaceChildren();
      info.update(null);
      return;
    }
    info.update({
      name: image.name,
      size: t("ui.data.lightbox.dimensions", { width: formatNumber(image.width), height: formatNumber(image.height) }),
      position: t("ui.label.position", { index: formatNumber(queue.index() + 1), total: formatNumber(queue.state().total) }),
      item: null,
      boxes: say("ui.boxes.count", { count }),
      term: shaped ? "ui.shapes.info.boxes" : "ui.boxes.info.boxes",
      how: "",
      hasReference: Boolean(image.reference),
      rejected: rejectedRows(currentState()),
    });
    if (box) {
      holder.replaceChildren(
        el("span", { class: "current-state", text: say("ui.boxes.selected") }),
        el("span", { class: "class-chip current-chip", style: `--c: ${item?.color ?? "transparent"}` }, item ? classSwatch(item) : null, el("span", { class: "class-chip-name", text: item?.name ?? box.class_id })),
        el("span", { class: "muted current-how", text: editor.describe(box) }),
      );
      return;
    }
    const guess = review.selected();
    if (held && !review.revealed(image.id)) {
      holder.dataset.review = "yes";
      holder.replaceChildren(...held);
      return;
    }
    if (guess) {
      holder.dataset.review = "yes";
      holder.replaceChildren(...(held ? [held[0]] : []), ...reviewStrip(guess));
      return;
    }
    const current = byId.get(currentId);
    const state = currentState();
    const known = state ? imageState(state) : null;
    const word = known ? el("span", { class: "box-state" }, icon(known.icon), el("span", { text: say(known.key) })) : null;
    if (state && count === 0 && !state.complete) {
      holder.replaceChildren(
        word,
        el("span", { class: "current-state", text: say("ui.boxes.count", { count }) }),
        ...[firstBoxHint(current, true)].filter(Boolean),
        el("button", { type: "button", class: "btn btn-secondary btn-sm label-nothing", id: "label-nothing", title: say("ui.boxes.nothing_hint"), onclick: () => toggleComplete(true) }, el("span", { text: say("ui.boxes.nothing") }), el("kbd", { text: "Ctrl+Enter" })),
      );
      return;
    }
    // the how-to is for the first boxes of a project; after the first drawn box it lives in the `?` dialog
    holder.replaceChildren(...[word, el("span", { class: "current-state", text: say("ui.boxes.count", { count }) }), firstBoxHint(current)].filter(Boolean));
  }

  /**
   * Say on its own line under the strip why a flagged box is there (the image marked as empty in which the model
   * found something), at any width; the line goes away when another box or image is on screen.
   * @param {Object|null} guess - the suggested box that is selected, or null when none is shown.
   */
  function paintCheckNote(guess) {
    const note = q("#label-note");
    if (guess?.check) {
      note.hidden = false;
      note.dataset.kind = CHECK_NOTE;
      note.replaceChildren(el("span", { text: t("ui.boxreview.check_note") }));
    } else if (note.dataset.kind === CHECK_NOTE) {
      note.hidden = true;
      delete note.dataset.kind;
    }
  }

  /**
   * Build the brush of Correct for a suggested mask or region: brush and eraser, the size and a button that gives the
   * pixels back as the model made them (issue #808).
   * @returns {HTMLElement} the group of tools.
   */
  function fixTools() {
    const brush = review.brush();
    const words = { brush: ["ui.maskreview.fix.brush", "ui.maskreview.fix.brush_key"], eraser: ["ui.maskreview.fix.eraser", "ui.maskreview.fix.eraser_key"] };
    const tools = Object.keys(words).map((tool) => el("button", { type: "button", class: "segmented-btn", "data-fix": tool, text: t(words[tool][0]), title: t(words[tool][1]), "aria-pressed": String(brush.tool() === tool), onclick: () => brush.setTool(tool) }));
    const value = el("span", { class: "fix-size-value", text: t("ui.brush.size_value", { size: formatNumber(brush.size()) }) });
    const slider = el("input", { type: "range", class: "fix-size", min: "0", max: String(SLIDER_STEPS), step: "1", value: String(sliderOfSize(brush.size())), "aria-label": t("ui.maskreview.fix.size"), title: t("ui.maskreview.fix.size_hint"), "aria-valuemin": String(SIZE_MIN), "aria-valuemax": String(SIZE_MAX) });
    slider.addEventListener("input", () => {
      brush.setSize(sizeOfSlider(Number(slider.value)));
      value.textContent = t("ui.brush.size_value", { size: formatNumber(brush.size()) });
    });
    const restore = el("button", { type: "button", class: "btn btn-secondary btn-sm", "data-fix": "restore", text: t("ui.maskreview.fix.restore"), title: t("ui.maskreview.fix.restore_hint"), onclick: () => brush.restore() });
    restore.disabled = !brush.touched();
    return el(
      "span",
      { class: "fix-tools", role: "group", "aria-label": t("ui.maskreview.fix.group") },
      el("span", { class: "segmented fix-modes" }, ...tools),
      slider,
      value,
      restore,
      ...(brush.reduced() ? [el("span", { class: "muted fix-reduced", text: t("ui.brush.reduced") })] : []),
    );
  }

  /**
   * Build the strip of the suggested box that is selected: its place in the list, its chip and the answers.
   * @param {Object} guess - the suggested box.
   * @returns {HTMLElement[]} the parts of the strip.
   */
  function reviewStrip(guess) {
    const look = review.look(guess);
    const editing = review.editing();
    return [
      el("span", { class: "current-state", text: t(shaped ? "ui.maskreview.position" : "ui.boxreview.position", { kind: shaped ? t(KIND_WORDS[guess.kind]) : "", index: formatNumber(review.index() + 1), total: formatNumber(review.count()) }) }),
      suggestionChip(byId.get(look.classId) ?? null, guess.level),
      el(
        "span",
        { class: "answer-buttons", role: "group", "aria-label": t("ui.review.answers") },
        el("button", { type: "button", class: "btn btn-primary", text: t("ui.review.accept"), title: t("ui.review.accept_key"), onclick: () => answerSuggestion(false) }),
        el("button", { type: "button", class: "btn btn-secondary", text: t("ui.boxreview.correct"), title: t(shaped ? "ui.maskreview.correct_key" : "ui.boxreview.correct_key"), "aria-pressed": String(editing), onclick: () => review.setEditing(!editing) }),
        el("button", { type: "button", class: "btn btn-secondary", text: t("ui.review.reject"), title: t("ui.review.reject_key"), onclick: () => answerSuggestion(true) }),
      ),
      ...(shaped && editing ? [fixTools()] : []),
      el("span", { class: editing ? "muted current-how current-editing" : "muted current-how", text: t(editing ? (shaped ? "ui.maskreview.editing" : "ui.boxreview.editing") : (shaped ? "ui.maskreview.hint" : "ui.boxreview.hint")), title: t(editing ? (shaped ? "ui.maskreview.editing" : "ui.boxreview.editing") : (shaped ? "ui.maskreview.hint" : "ui.boxreview.hint")) }),
    ];
  }

  /**
   * Select a row of the Shapes tab: a box of the person, or a suggestion (the box is then deselected so the strip
   * shows the answers of the suggestion).
   * @param {string} id - the id of the box or of the suggestion.
   * @param {boolean} guess - true for a suggestion.
   */
  function selectShape(id, guess) {
    if (!guess) {
      editor.select(id);
      return;
    }
    if (editor.selected()) {
      editor.select(null);
    }
    review.select(id, true);
  }

  /**
   * Delete the selected box, or reject the selected suggestion when no box is selected (Delete, "Delete box").
   */
  function deleteSelection() {
    if (editor.selected()) {
      editor.deleteSelected();
    } else if (review.active()) {
      answerSuggestion(true);
    }
  }

  /**
   * Reject one suggestion (Delete or Reject on its row of the Shapes tab); after the last one of the image, say how
   * it starts to teach.
   * @param {string} id - the suggestion.
   */
  function rejectSuggestion(id) {
    if (review.rejectOne(id) && review.count() === 0) {
      sayAllAnswered();
    }
  }

  /**
   * Answer the selected suggested box; after the last one of the image, say how it starts to teach.
   * @param {boolean} reject - true for Reject, false for Accept.
   */
  function answerSuggestion(reject) {
    if ((reject ? review.reject() : review.accept()) && review.count() === 0) {
      sayAllAnswered();
    }
  }

  /**
   * Keep the image on screen once its last suggested box is answered: boxes may still be missing, and only an image
   * marked complete teaches the model (Mark complete then opens the next image when auto-advance is on).
   */
  function sayAllAnswered() {
    if (currentState()?.complete) {
      return;
    }
    showToast(t(shaped ? "ui.maskreview.all_answered" : "ui.boxreview.all_answered"), { kind: "info", plain: true, group: "complete-pending" });
  }

  /**
   * Take an answer (or an undo) of a suggested box that the server saved: show the label it made.
   * @param {string} imageId - the image.
   * @param {Object} state - what the server keeps now.
   */
  function reviewSaved(imageId, state) {
    saved(imageId, state);
    if (queue.current()?.id === imageId) {
      editor.setBoxes(state.boxes, session.seen(imageId));
      paintShapes();
      paintCurrent();
    }
  }

  /**
   * Group the rejected boxes of an image that still weigh by class, for Info > Rejected.
   * @param {Object|null} state - the state of the image.
   * @returns {Array<{item: Object, model: number|null, at: string|null, count: number}>} one row per class, in the
   *   order of its first rejection; the model and date are those of its newest one.
   */
  function rejectedRows(state) {
    const rows = new Map();
    for (const row of state?.rejected ?? []) {
      if (row.forgotten_at || !byId.has(row.class_id)) {
        continue;
      }
      const known = rows.get(row.class_id);
      rows.set(row.class_id, { item: byId.get(row.class_id), model: row.model, at: row.at, count: (known?.count ?? 0) + 1 });
    }
    return [...rows.values()];
  }

  /**
   * Forget the rejected boxes of a class on the image on screen (Info > Rejected > Forget), with Undo: the next
   * version may suggest them again.
   * @param {string} classId - the class.
   * @param {boolean} restore - true to give them back (the Undo of the toast).
   * @returns {Promise<void>} resolves when the API has answered.
   */
  async function forgetRejected(classId, restore = false) {
    const image = queue.current();
    if (!image) {
      return;
    }
    const index = rejectedRows(currentState()).findIndex((row) => row.item.id === classId);
    await session.flush();
    try {
      const body = { rev: session.state(image.id)?.rev ?? 0, class_id: classId, ...(restore ? { restore: true } : {}) };
      const out = await api(`${typePath(project.id, project.type)}/suggestions/${image.id}/forget`, { method: "POST", body, quiet: true });
      reviewSaved(image.id, session.adopt(image.id, out));
    } catch (error) {
      if (!signal.aborted) {
        showToast(t("ui.review.not_saved"), { kind: "error", plain: true, actionLabel: t("ui.retry"), onAction: () => forgetRejected(classId, restore) });
      }
      return;
    }
    if (restore || signal.aborted || queue.current()?.id !== image.id) {
      return;
    }
    info.focusRejected(index);
    showToast(t("ui.label.rejected.forgotten"), { kind: "ok", plain: true, actionLabel: t("ui.label.undo"), timeout: UNDO_TOAST_MS, onAction: () => forgetRejected(classId, true), group: UNDO_GROUP });
  }

  /**
   * Draw the Shapes tab from the boxes of the editor.
   */
  function paintShapes() {
    const state = currentState();
    shapes.update(editor.boxes(), selectedId, state ? { complete: state.complete, absent: state.absent } : null, review.list(), review.selected()?.id ?? null);
    tabs.refresh();
    paintButtons();
  }

  /**
   * Open or close the queue of images.
   * @param {boolean} open - true to show it.
   */
  function setQueueOpen(open) {
    queueOpen = open;
    writeSetting(QUEUE_KEY, open ? "open" : "closed");
    q("#label-layout").dataset.queue = open ? "open" : "closed";
    q("#label-queue-panel").hidden = !open;
    rail.setPressed("queue", open);
    rail.setLabel("queue", open ? "ui.label.queue.hide" : "ui.label.queue.show");
    if (open) {
      queue.reveal();
    }
  }

  /**
   * Choose a tool of the rail.
   * @param {"select"|"box"|"polygon"|"brush"|"eraser"|"segment"|"pan"} tool - the tool.
   */
  function setTool(tool) {
    editor.setTool(tool);
    if (rail.element.contains(document.activeElement)) {
      canvas.element.focus({ preventScroll: true });  // a tool picked on the rail: Enter and Esc then act on the image (issue #848)
    }
    if (shaped && editor.brush.active() && !brushHinted && !draw?.isOpen() && window.matchMedia(PHONE).matches) {  // Draw mode is the way to paint with a finger
      brushHinted = true;  // once: painting works on a phone, it is only easier on a bigger screen (issue #226)
      showToast(t("ui.brush.phone_hint"), { timeout: UNDO_TOAST_MS, group: DRAW_HINT });
    }
    draw?.setTool(tool);
    for (const item of TOOLS[project.type] ?? []) {
      rail.setPressed(item.id, item.id === tool);
    }
    canvas.element.dataset.tool = tool;
  }

  /**
   * Make a class the current one (new boxes take it) and give it to the selected box.
   * @param {{id: string}} item - the class.
   */
  function chooseClass(item) {
    currentId = item.id;
    picker.setCurrent(item.id);
    draw.closeSheet();
    if (!editor.setClassOfSelected(item.id)) {
      paintCurrent();
    }
  }

  /**
   * Make a class from a name typed in the picker and make it the current one.
   * @param {string} name - the name typed.
   * @returns {Promise<void>} resolves when the class exists; rejects with the refusal of the API.
   */
  async function createClass(name) {
    const made = await api(`${base}/classes`, { method: "POST", body: { name }, quiet: true });
    classes.push(made);
    byId.set(made.id, made);
    picker.setClasses([...classes]);
    queue.setClasses(classes);
    filters.setClasses(classes);
    progress.setClasses(classes);
    showToast(t("ui.label.class_created", { name: made.name }), { kind: "ok" });
    chooseClass(made);
  }

  /**
   * Keep a change of the editor: history, save, Shapes tab and the strip.
   * @param {Object[]} boxes - the boxes now.
   * @param {string} kind - what changed (`add`, `move`, `resize`, `delete`, `class`).
   */
  function changed(boxes, kind) {
    shapes.setAllHidden(false);  // a new or changed box is never drawn out of sight
    const image = queue.current();
    const state = image ? session.state(image.id) : null;
    if (!state) {
      return;
    }
    review.forgetUndo(image.id);  // the last write is now a change of the person, not an answer
    // a class gets a box: it is no longer "not here"
    const absent = state.absent.filter((classId) => !boxes.some((box) => box.class_id === classId));
    recount(state, { ...state, boxes, absent });
    session.change(image.id, { ...state, boxes, absent });
    queue.setBoxes(image.id, { boxes: boxes.length, complete: state.complete });
    leftMeasure(image.id, boxes.length);
    if (kind === "add") {
      writeSetting(hintKey, "seen");
    }
    paintShapes();
    paintCurrent();
    announce(say(`ui.boxes.done.${kind}`));
  }

  /**
   * Say something to a screen reader through the live strip.
   * @param {string} text - the sentence.
   */
  function announce(text) {
    q("#label-live").textContent = text;
  }

  /**
   * Correct the queue and the counts after a write the server accepted.
   * @param {string} imageId - the image.
   * @param {Object} state - what the server keeps.
   */
  function saved(imageId, state) {
    queue.setBoxes(imageId, { boxes: state.boxes.length, complete: state.complete });
    leftMeasure(imageId, state.boxes.length);
    window.clearTimeout(summaryTimer);
    summaryTimer = window.setTimeout(refreshSummary, SUMMARY_DELAY_MS);
  }

  /**
   * Move the counters at once when a change makes an image labeled or unlabeled or adds or removes the last box of a
   * class: the header, the tabs (To label and Labeled) and the classes. An image whose suggested boxes still wait for
   * an answer stays in review, so a box drawn there never makes it labeled (issue #646, the rule of the server). The
   * summary read after the save confirms them, so the numbers never trail the last action.
   * @param {Object} before - the state of the image before the change.
   * @param {Object} after - its state after the change.
   */
  function recount(before, after) {
    const waiting = review.tally().total > 0;
    const delta = waiting ? 0 : Number(isLabeled(after)) - Number(isLabeled(before));
    const was = new Set(before.boxes.map((box) => box.class_id));
    const now = new Set(after.boxes.map((box) => box.class_id));
    const perClass = { ...summary.per_class };
    let classChanged = false;
    for (const id of new Set([...was, ...now])) {
      if (was.has(id) !== now.has(id)) {
        perClass[id] = Math.max(0, (perClass[id] ?? 0) + (now.has(id) ? 1 : -1));
        classChanged = true;
      }
    }
    if (delta !== 0 || classChanged) {
      summary = { ...summary, labeled: summary.labeled + delta, unlabeled: summary.unlabeled - delta, per_class: perClass };
      progress.update(summary);
      picker.setCounts(summary.per_class);
    }
    if (delta !== 0 && counts) {
      counts = { ...counts, to_label: Math.max(0, counts.to_label - delta), labeled: Math.max(0, counts.labeled + delta) };
      reviewFilter.setCounts(counts, loadedModel);
    }
  }

  /**
   * Read the summary again and redraw the progress and the counts of the classes (later while a change waits to
   * be saved, since the server does not know it yet).
   */
  async function refreshSummary() {
    if (session.pending()) {
      summaryTimer = window.setTimeout(refreshSummary, SUMMARY_DELAY_MS);
      return;
    }
    try {
      summary = await readSummary();
      progress.update(summary);
      picker.setCounts(summary.per_class);
      counts = (await readReview()) ?? counts;
      reviewFilter.setCounts(counts, loadedModel);
      checkVersion();
      readSteps();
      learn.refresh();
    } catch (error) {
      /* the numbers on screen stay */
    }
  }

  /**
   * Compare the version the suggestions come from now with the one on screen. The first version just fills the list
   * (nothing was under the hands of the person); a newer one changes the line of the model to "Updated by mN" with
   * Show, and the list, the open image and the focus stay as they are until the person presses it.
   */
  function checkVersion() {
    const latest = counts?.model ?? null;
    if (latest === null) {
      return;
    }
    if (loadedModel === null) {
      loadedModel = latest;
      errorLayer.setModel(loadedModel);
      reviewFilter.setCounts(counts, loadedModel);
      if (filter.kind === "review" && queue.state().total === 0) {
        queue.reload(filter);  // the "Learn first" empty state is replaced in place by the list
      }
      return;
    }
    reviewFilter.setNewer(latest === loadedModel ? null : latest);
  }

  /**
   * Show the suggestions of a newer version (Show, Shift+N): the list and the counts are read again for the same
   * filter and the open image is selected again at the same place; its suggested boxes are drawn again. A label
   * already stored is never touched.
   * @param {number} model - the version to show.
   * @returns {Promise<void>} resolves when the list is in; rejects when it could not be read (the line stays).
   */
  async function showNewer(model) {
    const image = queue.current();
    const keep = image ? { id: image.id, index: queue.index() } : { id: "", index: 0 };
    review.forgetAll();
    if (!(await queue.reload(filter, keep))) {
      throw new Error("not loaded");
    }
    loadedModel = model;
    errorLayer.setModel(loadedModel);
    counts = (await readReview()) ?? counts;
    reviewFilter.setCounts(counts, loadedModel);
    checkVersion();
    readSteps();
  }

  /**
   * Open the dialog that accepts the Likely boxes (or masks and regions) of the scope as they are, after a sample was
   * checked.
   */
  function openBatch() {
    openBoxBatch({
      base,
      scope,
      shaped,
      likely: likelyInScope,
      className: (id) => byId.get(id)?.name ?? id,
      onDone: () => window.location.reload(),  // the labels changed under every cached image: start from what is stored
    });
  }

  /**
   * Read the cutoffs of the threshold slider (placed by rank of the scores of the suggestions of the scope), and for
   * masks and regions whether the version that suggested gives real scores (without them the slider stays out).
   * @returns {Promise<void>} resolves when the slider has them (it keeps its steps when they cannot be read).
   */
  async function readSteps() {
    if ((counts?.to_review ?? 0) === 0 && threshold.value() === 0) {
      threshold.setBatch(0);
      return;
    }
    try {
      const query = new URLSearchParams(scope ? scopeQuery(scope) : {});
      const out = await api(`${base}/suggestions/summary?${query}`, { quiet: true });
      likelyInScope = { boxes: out.boxes.likely ?? 0, images: out.images.likely ?? 0 };
      scopeScored = out.provides_scores === true;
      threshold.setBatch(likelyInScope.boxes, out.likely ?? null);
      if (!shaped || scopeScored) {
        threshold.setSteps(out.thresholds);
      }
      review.setThreshold(threshold.value());
      review.setLevels(threshold.levels());
      paintThreshold();
    } catch (error) {
      /* the slider keeps the steps it has */
    }
  }

  /**
   * Remember that boxes a person made took an image kept to measure out of the measure (the band goes away).
   * @param {string} imageId - the image.
   * @param {number} boxes - how many boxes it has now.
   */
  function leftMeasure(imageId, boxes) {
    const image = queue.current();
    if (boxes > 0 && image?.id === imageId && image.reference && !image.reference.seen) {
      queue.update(imageId, { reference: { ...image.reference, seen: true } });
    }
  }

  /**
   * Build the parts of the strip for an image kept to measure while the review includes it: an amber chip (its title
   * says why), the line "Saving boxes takes it out of the measure" and, until the person asks, "Show suggestions"
   * (no suggested box is drawn on it, so a blind label stays possible).
   * @param {Object|null} image - the image on screen, or null.
   * @returns {HTMLElement[]|null} the chip first, then the line and the button; null when the image is not kept to measure.
   */
  function heldPieces(image) {
    if (!(image && includeHeld && image.reference && !image.reference.seen)) {
      return null;
    }
    const chip = el("span", { class: "chip chip-warn held-chip", title: t("ui.boxreview.held_strip") }, el("span", { class: "held-icon", "aria-hidden": "true" }, icon("warning")), el("span", { text: t("ui.boxreview.held_chip") }));
    if (review.revealed(image.id)) {
      return [chip];
    }
    const reveal = el("button", { type: "button", class: "btn btn-secondary btn-sm held-show", text: t("ui.boxreview.show_held"), onclick: async () => { await review.reveal(image.id); paintCurrent(); } });
    return [chip, el("span", { class: "muted held-text", text: t("ui.boxreview.held_note") }), reveal];
  }

  /**
   * Show how many suggested boxes of the image on screen the slider shows, and whether "Accept all" has any to take.
   */
  function paintThreshold() {
    if (shaped) {
      threshold.setScored(review.scored() || scopeScored);
      threshold.setScores(review.scores());
      if (threshold.value() !== appliedThreshold) {
        appliedThreshold = threshold.value();
        review.setThreshold(appliedThreshold);
      }
    }
    const tally = review.tally();
    const image = queue.current();
    if (!shaped) {
      if (tally.total > 0) {
        answeredFor = image?.id ?? null;
      } else if (image?.id !== answeredFor) {
        answeredFor = null;
      }
      threshold.reserve(answeredFor !== null);  // the bar keeps its place when the last suggestion is answered
    }
    threshold.setTally({ ...tally, acceptable: review.acceptable() });
    if (image?.suggestion && tally.total === 0) {
      queue.update(image.id, { suggestion: null });  // every suggested box of the image was answered
    }
  }

  /**
   * Accept every Likely suggested box of the image that is shown (one write, one Undo); when none is left, say how
   * the image starts to teach.
   */
  function acceptAll() {
    if (review.acceptAll() > 0 && review.count() === 0 && review.tally().total === 0) {
      sayAllAnswered();
    }
  }

  /**
   * Ask what to keep when another tab changed the boxes of an image first.
   * @param {string} imageId - the image.
   * @param {Object} theirs - the state the server has.
   * @param {Object} mine - the state of this tab.
   */
  function askConflict(imageId, theirs, mine) {
    const show = () => {
      if (queue.current()?.id === imageId) {
        editor.setBoxes(session.state(imageId).boxes, session.seen(imageId));
        paintShapes();
        paintCurrent();
      }
    };
    let mineKept = false;
    openDialog({
      title: say("ui.boxes.conflict.title"),
      body: el("div", { class: "form" }, el("p", { text: say("ui.boxes.conflict.body", { theirs: theirs.boxes.length, mine: mine.boxes.length }) }), el("p", { class: "muted", text: t("ui.label.conflict.hint") })),
      actions: [
        { label: say("ui.boxes.conflict.keep_theirs"), kind: "secondary" },
        { label: say("ui.boxes.conflict.keep_mine"), kind: "primary", onClick: () => { mineKept = true; session.keepMine(imageId, theirs, mine); show(); } },
      ],
      // any other way out (the first button, Close, Esc) keeps what the other tab saved, as the hint says
      onClose: () => {
        if (!mineKept) {
          session.keepTheirs(imageId, theirs);
          show();
        }
      },
    });
  }

  /**
   * Show the empty state of the list in place of the stage (a title, one sentence, the one button that helps and a
   * link), or hide it; the rail, the bar and the toolbar of an image are hidden with it.
   * @param {{title: string, text: string, action: {label: string, onClick: Function}, link: {label: string, href: string}|null}|null} content - what to
   *   say, or null to hide the empty state.
   */
  function showEmptyState(content) {
    q("#label-layout").toggleAttribute("data-empty", content !== null);
    q("#label-empty-state").hidden = content === null;
    if (content === null) {
      return;
    }
    q("#label-empty-state-title").hidden = false;
    q("#label-empty-state-title").textContent = content.title;
    q("#label-empty-state-text").textContent = content.text;
    const button = q("#label-empty-state-action");
    button.textContent = content.action.label;
    button.onclick = content.action.onClick;
    const link = q("#label-empty-state-link");
    link.hidden = content.link === null;
    if (content.link !== null) {
      link.textContent = content.link.label;
      link.setAttribute("href", content.link.href);
    }
  }

  /**
   * Change the review filter from the screen itself (a button of the empty state) as if the person had.
   * @param {Object} next - the parts of the review filter to change (`segment`, `level`, `status`, `includeReference`).
   */
  function chooseReview(next) {
    const state = { segment: filter.kind === "status" ? "labeled" : filter.kind, level: filter.level ?? null, status: null, includeReference: includeHeld, order, ...next };
    reviewFilter.set(state);
    applyReview(state);
  }

  /**
   * Take the classes out of the filter ("Show all classes" of an empty list); the segment stays.
   */
  function showAllClasses() {
    classIds = [];
    filter = withClassIds(filter, []);
    filters.set(filter);
    queue.reload(filter);
    refreshSummary();
  }

  /**
   * Say why the list is empty, with the one button that helps: images kept to measure are named as the reason, and
   * an empty To label with nothing kept says that everything is labelled.
   */
  function showListEmpty() {
    const names = classIds.map((id) => byId.get(id)?.name).filter(Boolean);
    const held = counts?.held_back ?? 0;
    const link = { label: say("ui.boxes.empty.import_more"), href: sectionHref("data") };
    if (names.length === 0 && filter.kind === "to_label") {
      if (!includeHeld && held > 0) {
        showEmptyState({
          title: say("ui.boxes.empty.held.title"),
          text: say("ui.boxes.empty.held.text", { count: formatNumber(held) }),
          action: { label: say("ui.boxes.empty.held.action"), onClick: () => chooseReview({ segment: "review", level: null, includeReference: true }) },
          link,
        });
      } else {
        showEmptyState({
          title: say("ui.boxes.empty.done.title"),
          text: say("ui.boxes.empty.done.text"),
          action: { label: say("ui.boxes.empty.done.action"), onClick: () => { window.location.hash = sectionHref("data"); } },
          link: null,
        });
      }
      return;
    }
    const empty = emptyList({ kind: filter.kind, hasModel: loadedModel !== null, level: filter.level ?? null, includeHeld, review: counts, waiting: summary?.unlabeled ?? 0, classNames: names, status: filter.status?.[0] ?? null });
    showEmptyState({
      title: t(EMPTY_TITLES[filter.kind] ?? "ui.boxes.empty.title.other"),
      text: empty.text,
      action: { label: empty.label, onClick: () => (empty.next === null ? learn.button.querySelector("button")?.focus() : empty.next.classes ? showAllClasses() : chooseReview(empty.next)) },
      link: null,
    });
  }

  /**
   * Open an image of the queue on screen with its boxes.
   * @param {number} index - its position (-1 when the queue is empty).
   * @param {Object|null} image - the image.
   */
  function showImage(index, image) {
    paintQueue();
    q("#label-note").hidden = true;
    delete q("#label-note").dataset.kind;
    dismissToastGroups(IMAGE_TOAST_GROUPS);  // what was said about the previous image is not about this one
    q("#label-name").textContent = image ? image.name : "";
    q("#label-name").title = image ? image.name : "";
    q("#label-sep").hidden = !image;
    q("#label-dimensions").textContent = image ? t("ui.data.lightbox.dimensions", { width: formatNumber(image.width), height: formatNumber(image.height) }) : "";
    selectedId = null;
    editor.setBoxes([]);
    review.clear();
    shapes.resetView();
    paintShapes();
    paintCurrent();
    showEmptyState(null);
    if (!image) {
      canvas.fit();
      q("#label-canvas").classList.add("is-empty");
      showListEmpty();
      return;
    }
    q("#label-canvas").classList.remove("is-empty");
    editor.setImage(image.width, image.height);
    editor.segmentImage?.(image.id, queue.itemAt(index + 1)?.id ?? null);
    review.setImage(image.width, image.height);
    review.open(image.id);
    errorLayer.refresh();
    canvas.show({ thumb: `/api/images/${image.id}/thumb`, src: `/api/images/${image.id}/file`, alt: image.name, width: image.width, height: image.height });
    for (let step = 1; step <= PRELOAD_AHEAD; step += 1) {
      const next = queue.itemAt(index + step);
      if (next) {
        canvas.preload(`/api/images/${next.id}/file`);
        session.load(next.id).catch(() => undefined);
        review.prefetch(next.id);
      }
    }
    session.load(image.id).then(
      (state) => {
        if (signal.aborted || queue.current()?.id !== image.id) {
          return;
        }
        editor.setBoxes(state.boxes, session.seen(image.id));
        queue.setBoxes(image.id, { boxes: state.boxes.length, complete: state.complete });
        paintShapes();
        paintCurrent();
      },
      (error) => paintSave("error", error),
    );
  }

  /**
   * Undo or redo the last change of the image on screen.
   * @param {boolean} back - true to undo, false to redo.
   */
  function travel(back) {
    const image = queue.current();
    if (back && image && review.canUndo(image.id)) {
      review.undo(image.id);  // the last write was an answer to a suggested box: the server takes it back
      return;
    }
    if (back && image && !session.canUndo(image.id) && markedId !== null) {
      const target = undoTarget();
      if (target !== null) {
        undoOn(target);  // the image marked complete before this one opened: go back to it, as in classes
        return;
      }
    }
    const before = image ? session.state(image.id) : null;
    const state = image ? (back ? session.undo(image.id) : session.redo(image.id)) : null;
    if (state !== null && before) {
      recount(before, state);
    }
    if (state === null) {
      showToast(t(back ? "ui.label.undo.nothing" : "ui.boxes.redo_nothing"));
      return;
    }
    editor.setBoxes(state.boxes, session.seen(image.id));
    queue.setBoxes(image.id, { boxes: state.boxes.length, complete: state.complete });
    paintShapes();
    paintCurrent();
    announce(t(back ? "ui.label.undo.done" : "ui.boxes.redo_done"));
  }

  /**
   * Give the part of the image that is visible in the panel, relative to the image.
   * @returns {{x: number, y: number, w: number, h: number}} the visible rectangle.
   */
  function visible() {
    const frame = canvas.layer("labels").getBoundingClientRect();
    const view = canvas.element.getBoundingClientRect();
    const x = Math.max(0, (view.left - frame.left) / frame.width);
    const y = Math.max(0, (view.top - frame.top) / frame.height);
    const right = Math.min(1, (view.right - frame.left) / frame.width);
    const bottom = Math.min(1, (view.bottom - frame.top) / frame.height);
    return { x, y, w: Math.max(0, right - x), h: Math.max(0, bottom - y) };
  }

  /**
   * Cycle the fill of the boxes (O) and keep it for the project.
   */
  function cycleFill() {
    fill = nextOpacity(fill);
    writeSetting(fillKey, String(fill));
    editor.setFill(fill);
    paintButtons();
    announce(say("ui.boxes.fill", { value: formatNumber(fill) }));
  }

  /**
   * Go to the next annotation type of the project (T).
   */
  function nextType() {
    const list = project.typeList ?? [];
    if (list.length < 2) {
      return;
    }
    const at = list.findIndex((item) => item.id === project.type);
    chooseType(project.id, list[(at + 1) % list.length].id);
    restart();
  }

  /**
   * Tell whether a key is a plain Enter that the screen may take (a focused button, link or summary keeps its own).
   * @param {KeyboardEvent} event - the key.
   * @returns {boolean} true for Enter or the Enter of the keypad outside a button.
   */
  function isEnter(event) {
    return ["Enter", "NumpadEnter"].includes(event.code) && !event.target.closest?.("button, a, summary");
  }

  /**
   * Tell what Enter does now: accept the selected suggestion, add a box (Box tool), or nothing.
   * @returns {"accept"|"add"|null} the action.
   */
  function enter() {
    return enterAction({ suggestion: review.active(), boxSelected: editor.selected() !== null, tool: editor.tool() });
  }

  /**
   * The keys that act on the polygon being drawn or on the picked vertex; they come first, so Enter closes the
   * polygon and Backspace removes its last vertex before their other meanings (issue #225).
   * @returns {Object[]} the shortcuts.
   */
  function drawingKeys() {
    return [
      { match: (event) => isEnter(event) && !event.shiftKey && editor.drawing(), label: "Enter", description: () => t("ui.shapes.keys.close"), handler: () => editor.closeDraft() },
      { match: (event) => event.code === "Backspace" && editor.drawing(), label: "Backspace", description: () => t("ui.shapes.keys.remove_last"), handler: () => editor.removeLastPoint() },
      { match: (event) => isEnter(event) && !event.shiftKey && !editor.drawing() && editor.pickedPoints() === 1 && !review.active(), label: "Enter", description: () => t("ui.shapes.keys.insert"), handler: () => { if (editor.insertPoint()) { announce(t("ui.shapes.done.point")); } } },
    ];
  }

  /**
   * The keys of click-to-segment (issue #227); they come first, so Enter accepts, Backspace removes the last prompt
   * and `,` and `.` walk the candidates while it is the tool.
   * @returns {Object[]} the shortcuts.
   */
  function segmentKeys() {
    const sam = editor.sam;
    return [
      { match: (event) => event.code === "KeyS" && !event.shiftKey, label: "S", description: () => t("ui.sam.keys.tool"), handler: () => setTool("segment") },
      { match: (event) => isEnter(event) && !event.shiftKey && sam.hasCandidates() && !isTypingTarget(event.target), label: "Enter", description: () => t("ui.sam.keys.accept"), handler: () => sam.accept() },
      { match: (event) => event.code === "Backspace" && sam.busy(), label: "Backspace", description: () => t("ui.sam.keys.remove_last"), handler: () => sam.removeLast() },
      { match: (event) => (event.code === "Comma" || event.code === "Period") && !event.shiftKey && sam.active(), label: ", / .", description: () => t("ui.sam.keys.candidates"), handler: (event) => sam.walk(event.code === "Period" ? 1 : -1) },
    ];
  }

  /**
   * The calls of click-to-segment to the server (issue #227): prepare the images, decode the prompts, follow and
   * cancel the encoder, ask the consent to download the weights and stop the warm worker when the view closes.
   * @returns {Object} the service `shapes/mask-sam.js` takes.
   */
  function segmentService() {
    const path = `/api/projects/${encodeURIComponent(project.id)}/ml/sam`;
    return {
      prepare: (imageIds, consent, component) => api(`${path}/prepare`, { method: "POST", body: { image_ids: imageIds, consent, component }, quiet: true }),
      engines: () => api("/api/ml/sam/engines", { quiet: true }),
      decode: (body) => api(`${path}/decode`, { method: "POST", body, quiet: true }),
      outline: (body) => api(`${path}/outline`, { method: "POST", body, quiet: true }),
      job: (id) => api(`/api/jobs/${encodeURIComponent(id)}`, { quiet: true }),
      cancel: (id) => api(`/api/jobs/${encodeURIComponent(id)}/cancel`, { method: "POST", quiet: true }),
      consent: (error) => askConsent(error.params, "ui.sam.consent_accept", `${SAM_NAMES[error.params?.component] ?? "SAM 2.1"} ${error.params?.variant ?? ""}`.trim()),
      close: () => navigator.sendBeacon?.("/api/ml/sam/close"),
    };
  }

  /**
   * The keys of the brush and the eraser (issue #226); they come first, so `[` and `]` size the brush and Enter and
   * the arrows drive the keyboard pen while one of them is the tool.
   * @returns {Object[]} the shortcuts.
   */
  function brushKeys() {
    const brush = editor.brush;
    return [
      { codes: ["KeyR"], label: "R", description: () => t("ui.brush.keys.brush"), handler: () => setTool("brush") },
      { match: (event) => event.code === "KeyE" && !event.shiftKey && !review.active(), label: "E", description: () => t("ui.brush.keys.eraser"), handler: () => setTool(editor.tool() === "eraser" ? "brush" : "eraser") },
      // by the character typed: on a Brazilian keyboard `[` and `]` are not where the US keys are
      { match: (event) => BRACKETS.has(event.key) && brush.active(), label: "[ / ]", description: () => t("ui.brush.keys.size"), handler: (event) => brush.resize(event.key === "]" || event.key === "}", event.shiftKey) },
      { match: (event) => event.code === "KeyF" && event.shiftKey, label: "Shift + F", description: () => t("ui.brush.keys.holes"), handler: () => brush.fillHoles() },
      { match: (event) => isEnter(event) && !event.shiftKey && brush.active() && onImage(event.target), label: "Enter", description: () => t("ui.brush.keys.pen"), handler: () => brush.penToggle() },
      { match: (event) => event.code in ARROWS && !event.ctrlKey && brush.active() && onImage(event.target), label: "← ↑ → ↓", description: () => t("ui.brush.keys.move"), handler: (event) => { const [dx, dy] = ARROWS[event.code]; const step = Math.max(1, Math.round(brush.size() / 4)) * (event.shiftKey ? 4 : 1); brush.penMove(dx * step, dy * step); } },
    ];
  }

  /**
   * The keys of the brush on a suggested mask or region while it is corrected (issue #808): R brush, Shift + E eraser,
   * `[` and `]` the size and Ctrl+Z one stroke back. They only answer while Correct is on, so the keys of the mask tools
   * keep their meaning the rest of the time.
   * @returns {Object[]} the shortcuts.
   */
  function fixKeys() {
    const on = () => review.editing() && review.active();
    return [
      { match: (event) => on() && event.code === "KeyR" && !event.shiftKey, label: "R", description: () => t("ui.maskreview.keys.fix_brush"), handler: () => review.brush().setTool("brush") },
      { match: (event) => on() && event.code === "KeyE" && event.shiftKey, label: "Shift + E", description: () => t("ui.maskreview.keys.fix_eraser"), handler: () => review.brush().setTool("eraser") },
      { match: (event) => on() && BRACKETS.has(event.key), label: "[ / ]", description: () => t("ui.maskreview.keys.fix_size"), handler: (event) => review.brush().resize(event.key === "]" || event.key === "}", event.shiftKey) },
      { match: (event) => on() && event.code === "KeyZ" && !event.shiftKey && review.brush().touched(), mod: true, label: "Ctrl / ⌘ + Z", description: () => t("ui.maskreview.keys.fix_undo"), handler: () => review.brush().undoStroke() },
    ];
  }

  /**
   * The keys of the polygon tool (issue #225): P picks the tool, M switches between adding and cutting a hole, and
   * `,` and `.` walk the vertices of the selected polygon (then the arrows move the vertex and Delete removes it).
   * @returns {Object[]} the shortcuts.
   */
  function polygonKeys() {
    return [
      { codes: ["KeyP"], label: "P", description: () => t("ui.shapes.keys.polygon"), handler: () => setTool("polygon") },
      { codes: ["KeyM"], label: "M", description: () => t("ui.shapes.keys.mode"), handler: () => { if (editor.tool() !== "polygon") { setTool("polygon"); } announce(t(`ui.shapes.mode.${editor.toggleMode()}_on`)); } },
      { match: (event) => (event.code === "Comma" || event.code === "Period") && !event.shiftKey, label: ", / .", description: () => t("ui.shapes.keys.points"), handler: (event) => { const at = editor.walkPoint(event.code === "Period" ? 1 : -1); if (at) { announce(t("ui.shapes.point", { index: formatNumber(at.index), total: formatNumber(at.total) })); } } },
    ];
  }

  /**
   * Tell whether the keyboard focus is on the image or nowhere in particular (Tab then walks the boxes).
   * @param {EventTarget} target - where the key was pressed.
   * @returns {boolean} true on the canvas or the page body.
   */
  function onImage(target) {
    return target === document.body || canvas.element.contains(target);
  }

  // ---------- buttons ----------
  q("#label-prev").addEventListener("click", () => queue.move(-1));
  q("#label-next").addEventListener("click", () => queue.move(1));
  q("#label-zoom-in").addEventListener("click", () => canvas.zoomBy(1));
  q("#label-zoom-out").addEventListener("click", () => canvas.zoomBy(-1));
  q("#label-fit").addEventListener("click", () => canvas.fit());
  q("#label-undo").addEventListener("click", () => travel(true));
  redo.addEventListener("click", () => travel(false));
  q("#label-clear").addEventListener("click", () => deleteSelection());
  fillButton.addEventListener("click", cycleFill);
  completeButton.addEventListener("click", () => toggleComplete());
  q("#label-queue-close").addEventListener("click", () => setQueueOpen(false));

  // ---------- keys ----------
  registerScopedHotkeys(
    [
      ...(shaped ? fixKeys() : []),
      ...(shaped ? [...segmentKeys(), ...brushKeys(), ...drawingKeys()] : []),
      { match: (event) => review.acceptable() > 0 && event.shiftKey && event.code === "KeyA", label: "Shift + A", description: () => say("ui.boxes.keys.review_accept_all"), handler: () => threshold.askAcceptAll() },
      { codes: ["BracketLeft"], label: "[", description: () => say("ui.boxes.keys.threshold"), handler: () => threshold.step(-1) },
      { codes: ["BracketRight"], label: "]", description: () => say("ui.boxes.keys.threshold_more"), handler: () => threshold.step(1) },
      { match: (event) => review.active() && !event.shiftKey && (event.code === "KeyA" || (isEnter(event) && enter() === "accept")), label: "A / Enter", description: () => say("ui.boxes.keys.review_accept"), handler: () => answerSuggestion(false) },
      { match: (event) => review.active() && event.code === "KeyE", label: "E", description: () => say("ui.boxes.keys.review_correct"), handler: () => review.setEditing(!review.editing()) },
      { match: (event) => review.active() && event.code === "KeyX", label: "X", description: () => say("ui.boxes.keys.review_reject"), handler: () => answerSuggestion(true) },
      { codes: ["KeyV"], label: "V", description: () => say("ui.boxes.keys.select"), handler: () => setTool("select") },
      ...(shaped ? polygonKeys() : [{ codes: ["KeyB"], label: "B", description: () => say("ui.boxes.keys.box"), handler: () => setTool("box") }]),
      // the behaviour of H (tap to hide or show every shape, hold to peek) is in the key listeners below; this row only lists it
      { codes: ["KeyH"], label: "H", description: () => say("ui.boxes.keys.hide_all"), handler: () => {} },
      { match: (event) => DIGIT.test(event.code) && !event.shiftKey, label: "1–9", description: () => say("ui.boxes.keys.class"), handler: (event) => { const item = classes[Number(event.code.slice(-1)) - 1]; if (item) { if (review.editing()) { review.setClass(item.id); } else { chooseClass(item); } } } },
      { match: (event) => event.key === "/" && !event.shiftKey, label: "/", description: () => t("ui.label.keys.search"), handler: () => picker.focusSearch() },
      { match: (event) => isEnter(event) && !event.shiftKey && enter() === "add", label: "Enter", description: () => say("ui.boxes.keys.add"), handler: () => editor.addAtCentre(visible()) },
      { match: (event) => event.code in ARROWS && !event.ctrlKey && (editor.selected() !== null || review.editing()), label: "← ↑ → ↓", description: () => say("ui.boxes.keys.nudge"), handler: (event) => { const [dx, dy] = ARROWS[event.code]; const step = event.shiftKey ? BIG_STEP : 1; if (review.editing()) { review.nudge(dx * step, dy * step); } else { editor.nudge(dx * step, dy * step); } } },
      { match: (event) => !shaped && event.code in ARROWS && (editor.selected() !== null || review.editing()), mod: true, label: "Ctrl / ⌘ + ← ↑ → ↓", description: () => say("ui.boxes.keys.resize"), handler: (event) => { const [dx, dy] = ARROWS[event.code]; const step = event.shiftKey ? BIG_STEP : 1; if (review.editing()) { review.resizeBy(dx * step, dy * step); } else { editor.resizeBy(dx * step, dy * step); } } },
      { codes: ["ArrowLeft"], label: "←", description: () => t("ui.label.keys.previous"), handler: () => queue.move(-1) },
      { codes: ["ArrowRight"], label: "→", description: () => t("ui.label.keys.next"), handler: () => queue.move(1) },
      { match: (event) => event.code === "Tab" && onImage(event.target), label: "Tab", description: () => say("ui.boxes.keys.walk"), handler: (event) => { if (review.count() > 0) { review.walk(event.shiftKey ? -1 : 1); return; } const box = editor.walk(event.shiftKey ? -1 : 1); if (box) { announce(editor.describe(box)); } } },
      { codes: ["Delete", "Backspace"], label: "Delete", description: () => say("ui.boxes.keys.delete"), handler: () => deleteSelection() },
      { codes: ["KeyZ"], mod: true, label: "Ctrl / ⌘ + Z", description: () => t("ui.label.keys.undo"), handler: () => travel(true) },
      { match: (event) => (event.code === "KeyZ" && event.shiftKey) || event.code === "KeyY", mod: true, label: "Ctrl / ⌘ + Shift + Z", description: () => say("ui.boxes.keys.redo"), handler: () => travel(false) },
      { codes: ["Escape"], label: "Esc", description: () => say("ui.boxes.keys.escape"), handler: () => { if (review.editing()) { review.setEditing(false); } else if (!editor.cancel()) { if (editor.selected()) { editor.select(null); } else if (draw.isOpen()) { draw.close(); } else { setTool("select"); } } } },
      { codes: ["KeyO"], label: "O", description: () => say("ui.boxes.keys.fill"), handler: cycleFill },
      { match: (event) => event.code === "KeyN" && event.shiftKey && reviewFilter.newer() !== null, label: "Shift + N", description: () => t("ui.review.keys.newer"), handler: () => reviewFilter.show() },
      { codes: ["KeyN"], label: "N", description: () => say("ui.boxes.keys.not_here"), handler: () => toggleAbsent(currentId) },
      { match: (event) => event.code === "Enter" || event.code === "NumpadEnter", mod: true, label: "Ctrl / ⌘ + Enter", description: () => say("ui.boxes.keys.complete"), handler: () => toggleComplete(true) },
      { codes: ["KeyT"], label: "T", description: () => say("ui.boxes.keys.type"), handler: nextType },
      { match: (event) => event.key === "+" || event.key === "=", label: "+", description: () => t("ui.label.keys.zoom_in"), handler: () => canvas.zoomBy(1) },
      { match: (event) => event.key === "-" || event.key === "_", label: "−", description: () => t("ui.label.keys.zoom_out"), handler: () => canvas.zoomBy(-1) },
      { codes: ["Digit0", "Numpad0", "KeyF"], label: "0 / F", description: () => t("ui.label.keys.fit"), handler: () => canvas.fit() },
    ],
    signal,
  );
  // held keys: Space pans while it is down; H taps to hide or show every shape and, held past HOLD_MS, only peeks
  // (the shapes come back when it is released)
  document.addEventListener("keydown", (event) => {
    if (isTypingTarget(event.target) || event.ctrlKey || event.metaKey || event.altKey || document.querySelector("dialog[open]")) {
      return;
    }
    if (event.code === "Space" && !event.target.closest?.("button, a, summary, [role='option']")) {
      event.preventDefault();
      if (toolBeforeSpace === null) {
        toolBeforeSpace = editor.tool();
        setTool("pan");
      }
    } else if (event.code === "KeyE" && !shaped && !event.repeat && !review.active() && !errorLayer.button.hidden) {
      errorLayer.toggle();
    } else if (event.code === "KeyH" && !event.repeat) {
      hideKey = { was: shapes.allHidden(), at: Date.now() };
      shapes.setAllHidden(!hideKey.was);
    }
  }, { signal });
  document.addEventListener("keyup", (event) => {
    if (event.code === "Space" && toolBeforeSpace !== null) {
      setTool(toolBeforeSpace);
      toolBeforeSpace = null;
    } else if (event.code === "KeyH" && hideKey !== null) {
      if (Date.now() - hideKey.at > HOLD_MS) {
        shapes.setAllHidden(hideKey.was);
      }
      hideKey = null;
    }
  }, { signal });
  window.addEventListener("blur", () => {
    if (hideKey !== null) {
      shapes.setAllHidden(hideKey.was);
      hideKey = null;
    }
  }, { signal });
  window.addEventListener("beforeunload", (event) => {
    if (session.pending()) {
      session.flush();
      event.preventDefault();
    }
  }, { signal });
  signal.addEventListener("abort", () => session.flush(), { once: true });
  if (shaped) {
    // the warm worker of click-to-segment stops when the view closes or the page goes away
    const closeSegment = () => editor.sam.close();
    window.addEventListener("pagehide", closeSegment, { signal });
    signal.addEventListener("abort", closeSegment, { once: true });
  }

  const scopeBar = createScopeBar({ projectId: project.id, type: project.type, onChange: (next) => { writeSetting(scopeMemory, formatScope(next)); window.location.hash = sectionHref("label", next.task, next.job); } });
  scopeBar.setTasks(tasks);
  scopeBar.set(scope ?? WHOLE);

  /**
   * Show the Task and Job selects in the header.
   */
  function paintScope() {
    const holder = q("#label-scope");
    holder.hidden = false;
    scopeBar.refresh();
    const strip = scope?.job != null && scopeInfo !== null ? createScopeStrip({ task: scopeInfo.task, job: scope.job, jobs: scopeInfo.jobs, onJob: (job) => { window.location.hash = sectionHref("label", scope.task, job); } }) : null;
    holder.replaceChildren(scopeBar.element, ...(strip ? [strip] : []));
  }

  document.addEventListener(
    "cl:language",
    () => {
      canvas.element.setAttribute("aria-label", say("ui.boxes.canvas"));
      paintScope();
      progress.refresh();
      filters.refresh();
      reviewFilter.refresh();
      threshold.refresh();
      picker.refresh();
      queue.refresh();
      rail.refresh();
      draw.refresh();
      tabs.refresh();
      tune.refresh();
      shapes.refresh();
      learn.refreshTexts();
      paintButtons();
      paintQueue();
      paintZoom(canvas.zoom());
      paintSave(q("#label-save").dataset.state ?? "saved");
      review.redraw();
      paintStrip();
      if (!q("#label-note").hidden && q("#label-note").dataset.kind === HELP_NOTE) {
        paintHelp();
      }
    },
    { signal },
  );

  q("#label-current").after(el("p", { class: "sr-only", id: "label-live", role: "status", "aria-live": "polite" }));
  q("#label-app").hidden = false;
  document.body.dataset.workspace = "label";
  signal.addEventListener("abort", () => delete document.body.dataset.workspace, { once: true });
  setQueueOpen(queueOpen);
  setTool(firstTool);
  paintScope();
  paintButtons();
  paintZoom(1);
  paintSave("saved");
  readSteps();
  // a version applied while the tab was away is offered with Show when the person comes back
  document.addEventListener("visibilitychange", () => document.visibilityState === "visible" && refreshSummary(), { signal });
  await queue.reload(filter);
  firstLoad = false;
  paintQueue();
}
