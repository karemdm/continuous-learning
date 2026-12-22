/**
 * The state of the box Label screen: one object, built once by `createState`, that every module of the screen reads and writes, and the constants they share.
 * @module components/boxes/box-state
 */

import { SHAPE_TYPES, typePath } from "../../shell/types.js";
import { SEGMENTS } from "../review/review-filter.js";
import { wordsFor } from "../shapes/shape-words.js";
import { saved } from "./box-marks.js";

export const DEFAULT_TOOL = "box";  // a drag draws a box from the first image on: moving and selecting are the V tool
export const QUEUE_KEY = "label_queue";
/** The order of To label and Suggestions to review, remembered per project and type (as in classification). */
export const ORDER_KEY = "label_order";
/** The queue tab (To label, Suggestions to review, Labeled) the person was on, remembered per project and type. */
export const SEGMENT_KEY = "label_segment";
export const SUMMARY_DELAY_MS = 600;
/** The group of the hints of the draw mode: a newer one replaces the one on screen. */
export const DRAW_HINT = "draw-hint";
export const AUTO_KEY = "label_auto_advance";
/** The toasts that offer Undo replace each other: a run of images marked complete leaves one toast, not a stack over the image. */
export const UNDO_GROUP = "box-undo";
export const HELP_NOTE = "help";  // `data-kind` of the note that says once per project what complete images are for

/**
 * Tell whether an image counts as labeled in a type of boxes: it is marked complete (the rule of the server); an
 * image with shapes or a class marked absent and no complete mark is in progress, still work to do.
 * @param {{complete: boolean}} state - the state of the image.
 * @returns {boolean} true when it is labeled.
 */
export function isLabeled(state) {
  return Boolean(state.complete);
}

/**
 * Tell whether an image holds any work: a shape, the complete mark or a class marked absent.
 * @param {{boxes: Object[], complete: boolean, absent: string[]}} state - the state of the image.
 * @returns {boolean} true when it is labeled or in progress.
 */
export function isStarted(state) {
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
 * Make the state of the Label screen of a box type: what the person works on (the classes, the filter, the selected
 * box, the counters) and, as `null` until the build steps make them, the widgets of the screen. Every module of the
 * screen takes this object as its first argument; nothing else is shared.
 * @param {Object} options - what the page gives.
 * @param {HTMLElement} options.root - the page (the cloned `view-label` template).
 * @param {Object} options.project - the project with `type`, `typeList` and `classes` of that type.
 * @param {AbortSignal} options.signal - aborted when the person leaves the page.
 * @param {{task: number, job: number|null}|null} options.scope - label only the images of this task or job.
 * @param {Function} options.restart - draws the page again (after the type changed).
 * @returns {Object} the state.
 */
export function createState({ root, project, signal, scope, restart }) {
  const classes = project.classes;
  const shaped = SHAPE_TYPES.has(project.type);  // polygons and masks: the polygon editor, the same screen
  const firstTool = shaped ? "polygon" : DEFAULT_TOOL;
  return {
    root,
    project,
    signal,
    scope,
    restart,
    classes,
    shaped,
    firstTool,
    q: (selector) => root.querySelector(selector),
    byId: new Map(classes.map((item) => [item.id, item])),
    base: typePath(project.id, project.type),
    say: wordsFor(shaped),
    scopeMemory: `label_scope_${project.id}`,
    fillKey: shaped ? `shape_fill_${project.id}` : `box_fill_${project.id}`,
    orderKey: `${ORDER_KEY}.${project.id}.${project.type}`,
    segmentKey: `${SEGMENT_KEY}.${project.id}.${project.type}`,
    helpKey: `box_help_${project.id}`,
    hintKey: `box_hint_${project.id}`,
    tasks: [],
    scopeInfo: null,
    summary: null,  // the numbers of the scope (images, labeled, per class)
    counts: null,  // the three buckets of the review (to label, to review, labeled)
    asked: null,  // "Review these in Label" of Data, or an Overview count
    includeHeld: false,
    order: "default",
    classIds: [],
    filter: null,
    loadedModel: null,  // the version whose suggestions the list on screen shows; a newer one is offered with Show
    currentId: null,
    selectedId: null,  // the selected box when it is the only one
    selectedIds: [],  // every selected box (several with Shift, Ctrl or Ctrl+A)
    fill: 0,
    retryLast: null,
    summaryTimer: null,
    likelyInScope: { boxes: 0, images: 0 },
    toolBeforeSpace: null,
    toolBeforeDraw: firstTool,
    hideKey: null,  // the H key while it is down: `{was, at}` (whether the shapes were hidden, and when)
    autoAdvance: true,
    markedId: null,  // the image marked complete just before the next one opened: Undo goes back to it
    copies: new Map(),  // image id -> `{name, ids}`: the objects copied onto it from the previous image (`box-copy.js`)
    lastSource: null,  // `{id, name, boxes}`: the last image given objects here (`box-copy.js`)
    copyButton: null,
    copyPick: null,  // the arrow "Choose what to copy" (`box-copy-pick.js`)
    firstLoad: true,  // until the first list is in: the image area shows a quiet placeholder, not the empty state
    brushHinted: false,
    scopeScored: false,  // the version that suggested gives real scores, as the summary of the scope says (masks)
    appliedThreshold: 0,  // the cutoff the review of masks applies now
    answeredFor: null,  // the image whose suggestions were all answered: the bar of the threshold keeps its place on it
    panelReady: false,  // the Shapes tab is made below the review, which may draw before it
    queueOpen: false,
    progress: null,
    filters: null,
    reviewFilter: null,
    wide: null,
    canvas: null,
    session: null,
    editor: null,
    threshold: null,
    errorLayer: null,
    review: null,
    rail: null,
    tune: null,
    draw: null,
    queue: null,
    info: null,
    learn: null,
    shapes: null,
    tabs: null,
    picker: null,
    redo: null,
    fillButton: null,
    completeButton: null,
    scopeBar: null,
    check: null,  // "Check labels" (`components/label/label-check.js`)
  };
}
