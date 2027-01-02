/**
 * The filter of the review, shared by the Label queue and the Data grid: three exclusive segments that add up to
 * the images in scope, **To label | Suggestions to review | Labeled**, each with its count; under "Suggestions to
 * review" a row of level chips with counts (Likely, Uncertain, Don't know; icon and word, never a number beside a
 * level word; none pressed is every level, the pressed one pressed again shows them all), the toggle "Include images
 * kept to measure (N)" when some are held back, and the line that names the model the suggestions come from. Where
 * the page offers it, "All images" is the fourth segment: it lists every image, and so does the segment on screen
 * pressed again.
 *
 * The line of the model ("From model m3 (current)") has a fixed height and is drawn in every segment once a model
 * exists. When a newer version writes other suggestions, the same line changes in place to "Updated by m4. Show the
 * new suggestions" with a Show button (Shift+N): nothing below it moves and focus is not taken. It is a state of the
 * list, not a message: it has no close button and leaves only with Show.
 *
 * With `ordering` (the Label queue), "To label" and "Suggestions to review" also have the menu **Order**: their
 * usual order (import order, Uncertain first) or "Most useful first", explained in words (never a number) in the
 * popover of the "?" beside it, so the explanation never takes rows above the image. When the version shown kept no
 * order yet, the popover also says that the order is ready after the next learning, and the "?" is marked.
 *
 * The segments are a radiogroup (arrow keys move, Home and End jump); a change of the counts is announced politely.
 * It only draws and reports: the page reads the counts (`GET .../labels/summary`, block `suggestions`) and the list.
 * @module components/review/review-filter
 */

import { el } from "../../shell/dom.js";
import { formatNumber } from "../../shell/format.js";
import { t } from "../../shell/i18n.js";
import { icon } from "../../shell/icons.js";
import { CHECK } from "../../shell/image-filter.js";
import { createPopover } from "../popover.js";
import { LEVEL_ICONS, levelText } from "../provenance-chip.js";
import { paintOrder } from "./review-order.js";
import { noLikelyText } from "../boxes/box-threshold.js";
import { batchText } from "./review-levels.js";
import { paintSource, show } from "./review-source.js";

/** The segments, in the order they are drawn. */
export const SEGMENTS = ["to_label", "review", "labeled"];
/** The fourth segment, where the page offers it: every image of the scope in one list. */
const ALL = "all";
/** The level chips, in the order they are drawn (the queue itself is ordered Uncertain, Don't know, Likely). */
const LEVEL_CHIPS = ["likely", "uncertain", "dont_know"];
/**
 * The states under "Labeled" for a type of objects, in the order they are drawn (the first chip, All, has none). An
 * image in progress is not labeled: it stays in "To label".
 */
const STATUS_CHIPS = ["complete", "no_object"];
/** The count of the summary block for each segment. */
const SEGMENT_COUNTS = { to_label: "to_label", review: "to_review", labeled: "labeled" };

/**
 * @typedef {Object} ReviewState
 * @property {"to_label"|"review"|"labeled"|null} segment - the segment shown, or null for everything (or a class).
 * @property {string|null} level - the level of "Suggestions to review", or null for all of them.
 * @property {boolean} includeReference - true to include the images held back because they are kept to measure.
 * @property {"complete"|"no_object"|null} status - under "Labeled" of a type of objects: the state shown,
 *   or null for all of them.
 * @property {"default"|"useful"|"different"} order - the order of "To label" and "Suggestions to review" (with
 *   `ordering`; "different" only in "Suggestions to review" of an anomaly type).
 */

/**
 * Create the filter.
 * @param {Object} options - how it works.
 * @param {Function} options.onChange - called with the new `ReviewState` when the person changes it.
 * @param {Function} [options.onEverything] - called when the person presses "Show everything" (no link without it).
 * @param {Function} [options.listsEverything] - tells whether the list with no segment is every image (with the
 *   classes chosen): false while another list is on, such as the images with geometry issues, and "Show everything"
 *   is then not pressed.
 * @param {boolean} [options.boxes=false] - a type of objects: "Labeled" opens a row of states (All, Complete, No object) with counts (`status` of the summary), and "Suggestions to review" has the chip Check after the levels
 *   (the images marked as having no object where a version found a box, `check` of the summary).
 * @param {Function} [options.onShow] - called when the person presses Show on the line of a newer version; it returns a
 *   promise that rejects when the new suggestions could not be loaded.
 * @param {boolean} [options.ordering=false] - draw the menu Order in "To label" and "Suggestions to review".
 * @param {boolean} [options.different=false] - an anomaly type: the menu Order of "Suggestions to review" also has
 *   "Most different first" (the images that differ most from the Normal images first).
 * @param {Function} [options.words] - translates a text key (`wordsFor` of `shape-words.js` says shapes, not boxes, in a
 *   segmentation type); it words the hints of the tab Labeled and of the states.
 * @param {Function} [options.onLearn] - called when the person presses "Go to Learn" (under "Suggestions to review"
 *   while no model has learned); the link is not drawn without it.
 * @param {Function} [options.onClear] - called with the number of images to review when the person presses Clear
 *   suggestions, on the line of the model when the version of the suggestions no longer exists (`orphaned` of the
 *   summary); the button is not drawn without it.
 * @param {Function} [options.onBatch] - called when the person presses "Accept all Likely (whole task)…" (after the
 *   levels of "Suggestions to review"; not there while no suggestion is Likely); the button is not drawn without it.
 * @param {Function} [options.scope] - gives the task and job of the scope bar (null: the whole project), which the
 *   button names.
 * @param {boolean} [options.endInLevels=false] - the end of the filter (Show everything and the buttons a screen adds
 *   to `.review-end`) closes the row of the levels instead of the row of the segments, so it wraps with them as one
 *   block and never alone (Label).
 * @returns {Object} the filter: `element`, `set(state)`, `state()`, `setCounts(counts, model)`, `setModel(hasModel)`,
 *   `setNewer(model)`, `setLearning(on)`, `setPaused(on)`, `setOrderReady(ready)`, `openCount()` (the number on the
 *   open segment), `show()` (as the Show button) and `refresh()` (texts again).
 */
export function createReviewFilter({ onChange, onEverything = null, listsEverything = () => true, boxes = false, onShow = null, ordering = false, different = false, onLearn = null, onClear = null, onBatch = null, scope = () => null, words = t, endInLevels = false }) {
  const s = createState({ onChange, onEverything, listsEverything, boxes, onShow, ordering, onLearn, onClear, onBatch, scope, words, endInLevels });
  s.different = different;
  buildElements(s);
  s.include.addEventListener("change", () => change(s, { includeReference: s.include.checked }));
  s.segments.addEventListener("keydown", (event) => onSegmentKey(s, event));
  paint(s);
  return {
    element: s.element,
    set: (next) => setState(s, next),
    state: () => ({ ...s.state }),
    setCounts: (next, current = null) => setCounts(s, next, current),
    setModel: (on) => setModel(s, on),
    setNewer: (next) => setNewer(s, next),
    setOrderReady: (ready) => setOrderReady(s, ready),
    setLikely: (likely) => setLikely(s, likely),
    setLearning: (on) => setLearning(s, on),
    setPaused: (on) => setPaused(s, on),
    newer: () => s.newer,
    openCount: () => openCount(s),
    show: () => show(s),
    refresh: () => paint(s),
  };
}

/**
 * Make the state of the filter.
 * @param {Object} options - the options of `createReviewFilter`.
 * @returns {Object} the state: `state` is the `ReviewState`; `orderReady` false when the list asked
 *   for the most useful order and the version shown kept none (null: not known); `newer` the newer version that wrote
 *   other suggestions (the line offers Show), or null; `showState` "idle", "showing" (Show pressed, the list is
 *   loading) or "failed"; `justShown` the version just shown with Show (the line says so to a screen reader once).
 */
function createState(options) {
  return {
    ...options,
    state: { segment: "to_label", level: null, includeReference: false, status: null, order: "default" },
    orderReady: null,
    counts: null,
    model: null,
    hasModel: true,
    learning: false,
    paused: false,
    announced: null,
    newer: null,
    showState: "idle",
    justShown: null,
    likely: null,
  };
}

/**
 * Build the elements of the filter into its state.
 * @param {Object} s - the state of the filter.
 */
function buildElements(s) {
  s.segments = el("div", { class: "segmented review-segments", role: "radiogroup" });
  // the reason "Suggestions to review" is off, in view (a title does not show on a phone or to the keyboard)
  s.learnText = el("span");
  s.learnLink = s.onLearn ? el("button", { type: "button", class: "btn btn-link btn-sm", onclick: () => s.onLearn() }) : null;
  s.learnNote = el("p", { class: "muted review-learn-first", id: "review-learn-first" }, s.learnText, " ", s.learnLink);
  s.levels = el("div", { class: "review-levels", role: "group" });
  s.batch = s.onBatch ? el("button", { type: "button", class: "btn btn-secondary btn-sm review-batch", onclick: () => s.onBatch() }) : null;
  s.statuses = el("div", { class: "review-statuses", role: "group" });
  s.include = el("input", { type: "checkbox", class: "review-include-box" });
  s.includeText = el("span");
  s.includeHelp = el("span", { class: "muted review-include-help sr-only" });
  s.includeRow = el("label", { class: "check review-include" }, s.include, s.includeText, s.includeHelp);
  // why no box is Likely when the version could not calibrate the level, and how the level is set
  s.likelyNote = el("p", { class: "muted review-likely-note", hidden: true });
  s.source = el("div", { class: "review-source", role: "status", "aria-live": "polite", "aria-atomic": "true" });
  s.live = el("p", { class: "sr-only", role: "status", "aria-live": "polite" });
  s.orderSelect = el("select", { class: "input review-order-select", id: "review-order", onchange: () => chooseOrder(s, s.orderSelect.value) });
  s.orderLabel = el("label", { class: "review-order-label", for: "review-order" });
  s.orderInfo = el("button", { type: "button", class: "btn btn-ghost btn-icon btn-sm review-order-info", "aria-controls": "review-order-help" }, icon("help"));
  // the explanation floats under the "?" (Esc, a click outside or the focus leaving close it): never a row of the page
  s.orderHelp = el("div", { class: "muted popover-panel review-order-help", id: "review-order-help", hidden: true });
  s.orderBox = el("div", { class: "review-order" }, s.orderLabel, s.orderSelect, s.orderInfo, s.orderHelp);
  s.orderPopover = createPopover({ wrapper: s.orderBox, button: s.orderInfo, panel: s.orderHelp });
  // one row from 1280 px (the two rows are dissolved by the CSS), two on narrow screens: the segments with the order,
  // and (when there is something to say) the levels or the states and the toggle of the images kept to measure; the
  // model line is the tooltip of the segment unless a newer one is offered. The end (Show everything, then what the
  // screen adds) closes one of the two rows, always at its right
  s.end = el("div", { class: "review-end" });
  const upper = el("div", { class: "review-row review-row-upper" }, s.segments, s.orderBox, s.includeRow, s.endInLevels ? null : s.end);
  const lower = el("div", { class: "review-row review-row-lower" }, s.levels, s.statuses, s.batch, s.endInLevels ? s.end : null);
  s.element = el("div", { class: "review-filter" }, upper, s.learnNote, lower, s.likelyNote, s.source, s.live);
}

/**
 * Apply a change the person made.
 * @param {Object} s - the state of the filter.
 * @param {Partial<ReviewState>} next - what changes.
 */
function change(s, next) {
  s.state = { ...s.state, ...next };
  paint(s);
  s.onChange({ ...s.state });
}

/**
 * Show a state without calling `onChange`.
 * @param {Object} s - the state of the filter.
 * @param {ReviewState} next - the state.
 */
function setState(s, next) {
  s.state = { ...s.state, ...next };
  paint(s);
}

/**
 * Change the order of the list (the menu Order) and say so to a screen reader.
 * @param {Object} s - the state of the filter.
 * @param {string} order - "default", "useful" or "different".
 */
function chooseOrder(s, order) {
  s.orderReady = null;
  change(s, { order });
  s.live.textContent = t(`ui.review.order.announce_${order}`);
}

/**
 * Give a count of the summary, or null while it is not known.
 * @param {Object} s - the state of the filter.
 * @param {string} key - the key of the `suggestions` block.
 * @returns {number|null} the count.
 */
function count(s, key) {
  return s.counts ? (s.counts[key] ?? 0) : null;
}

/**
 * Give the number the open segment shows, which follows the labels at once, for the heading of the list.
 * @param {Object} s - the state of the filter.
 * @returns {number|null} the count, or null while it is unknown or a chip (a level, a state, the images kept to
 *   measure) narrows the list below the segment.
 */
function openCount(s) {
  const { segment, level, status, includeReference } = s.state;
  if (!segment || level !== null || status !== null || includeReference) {
    return null;
  }
  return count(s, SEGMENT_COUNTS[segment]);
}

/**
 * Tell whether there are suggestions to review: a model learned, or images still hold suggestions (also from a
 * version that no longer exists).
 * @param {Object} s - the state of the filter.
 * @returns {boolean} true when "Suggestions to review" is on.
 */
function canReview(s) {
  return s.hasModel || (count(s, "to_review") ?? 0) + (count(s, "held_back") ?? 0) > 0;
}

/**
 * Give the hint of a segment: Labeled says what it holds, and To label of boxes and shapes says it also holds the images in progress.
 * @param {Object} s - the state of the filter.
 * @param {string} segment - its id.
 * @returns {string|null} the hint, or null when the segment has none.
 */
function segmentHint(s, segment) {
  if (segment === "labeled") {
    return s.words(s.boxes ? "ui.review.segment_hint.labeled" : "ui.review.segment_hint.labeled_image");
  }
  return segment === "to_label" && s.boxes ? s.words("ui.review.segment_hint.to_label") : null;
}

/**
 * Build one segment.
 * @param {Object} s - the state of the filter.
 * @param {string} segment - its id.
 * @returns {HTMLElement} the radio button.
 */
function segmentButton(s, segment) {
  const chosen = s.state.segment === segment;
  const disabled = segment === "review" && !canReview(s);
  const value = count(s, SEGMENT_COUNTS[segment]);
  return el(
    "button",
    {
      type: "button",
      role: "radio",
      class: `review-segment is-${segment}`,
      "aria-checked": String(chosen),
      "aria-label": value === null ? t(`ui.review.segment.${segment}`) : `${t(`ui.review.segment.${segment}`)} ${formatNumber(value)}`,
      tabindex: chosen || disabled || (s.state.segment === null && segment === "to_label" && !s.onEverything) ? "0" : "-1",  // the one that is off stays reachable: it says why
      "aria-disabled": disabled ? "true" : null,
      "aria-describedby": disabled ? "review-learn-first" : null,
      title: disabled ? null : segmentHint(s, segment),
      "data-segment": segment,
      onclick: () => pickSegment(s, segment, chosen, disabled),
    },
    el(
      "span",
      { class: "review-segment-name" },
      el("span", { class: "review-name-long", text: t(`ui.review.segment.${segment}`) }),
      segment === "review" ? el("span", { class: "review-name-short", text: t("ui.review.segment_short.review"), "aria-hidden": "true" }) : null,
    ),
    el("span", { class: "review-count", text: value === null ? "" : formatNumber(value) }),
  );
}

/**
 * Build the fourth segment "All images": chosen while the list is every image of the scope.
 * @param {Object} s - the state of the filter.
 * @returns {HTMLElement} the radio button.
 */
function everythingButton(s) {
  const chosen = s.state.segment === null && s.listsEverything();
  return el(
    "button",
    {
      type: "button",
      role: "radio",
      class: "review-segment review-everything",
      "aria-checked": String(chosen),
      tabindex: chosen || s.state.segment === null ? "0" : "-1",
      title: t("ui.review.everything_help"),
      "data-segment": ALL,
      onclick: () => s.onEverything(),
    },
    el("span", { class: "review-segment-name", text: t("ui.review.everything") }),
  );
}

/**
 * Take a click on a segment: the one on screen pressed again shows everything (when the page offers it).
 * @param {Object} s - the state of the filter.
 * @param {string} segment - the segment clicked.
 * @param {boolean} chosen - true when it is the segment on screen.
 * @param {boolean} disabled - true when it is off (it only says why).
 */
function pickSegment(s, segment, chosen, disabled) {
  if (disabled) {
    return;
  }
  if (chosen && s.onEverything) {
    s.onEverything();
    return;
  }
  change(s, { segment, level: segment === "review" ? s.state.level : null, status: null });
}

/**
 * Build one level chip: pressed, it shows that level only; pressed again, every level.
 * @param {Object} s - the state of the filter.
 * @param {string} level - the level.
 * @returns {HTMLElement} the chip.
 */
function levelChip(s, level) {
  const value = count(s, level);
  const word = levelText(level);
  const pressed = s.state.level === level;
  return el(
    "button",
    {
      type: "button",
      class: `chip chip-level is-${level}`,
      "aria-pressed": String(pressed),
      "aria-label": value === null ? word : t("ui.review.level_count", { level: word, count: formatNumber(value) }),
      title: t(`ui.review.level_hint.${level}`),
      "data-level": level,
      onclick: () => change(s, { level: pressed ? null : level }),
    },
    el("span", { class: "suggest-icon", "aria-hidden": "true" }, icon(LEVEL_ICONS[level])),
    el("span", { class: "chip-level-word", text: word, "aria-hidden": "true" }),
    el("span", { class: "review-count", text: value === null ? "" : formatNumber(value), "aria-hidden": "true" }),
  );
}

/**
 * Build the chip "Check" of a type of boxes: the images marked as having no object where a version found a box.
 * @param {Object} s - the state of the filter.
 * @returns {HTMLElement} the chip.
 */
function checkChip(s) {
  const value = count(s, CHECK);
  const word = t("ui.review.check");
  return el(
    "button",
    {
      type: "button",
      class: "chip chip-level is-check",
      "aria-pressed": String(s.state.level === CHECK),
      "aria-label": value === null ? word : t("ui.review.level_count", { level: word, count: formatNumber(value) }),
      title: t("ui.review.check_hint"),
      "data-level": CHECK,
      onclick: () => change(s, { level: s.state.level === CHECK ? null : CHECK }),
    },
    el("span", { class: "suggest-icon", "aria-hidden": "true" }, icon("no_object")),
    el("span", { class: "chip-level-word", text: word, "aria-hidden": "true" }),
    el("span", { class: "review-count", text: value === null ? "" : formatNumber(value), "aria-hidden": "true" }),
  );
}

/**
 * Choose a state under "Labeled" and say how many images it has to a screen reader.
 * @param {Object} s - the state of the filter.
 * @param {string|null} status - the state, or null for all of them.
 * @param {string} word - its name.
 * @param {number|null} value - its count, or null while unknown.
 */
function chooseStatus(s, status, word, value) {
  change(s, { status });
  s.live.textContent = value === null ? "" : t("ui.status.live", { state: word, count: value });
}

/**
 * Build one chip of the states under "Labeled": pressed, it shows that state only; pressed again, every state.
 * @param {Object} s - the state of the filter.
 * @param {string} status - the state.
 * @returns {HTMLElement} the chip.
 */
function statusChip(s, status) {
  const counts = s.counts;
  const value = counts?.status ? (counts.status[status] ?? 0) : null;
  const total = counts?.status ? STATUS_CHIPS.reduce((sum, key) => sum + (counts.status[key] ?? 0), 0) : null;
  const word = t(`ui.status.${status}`);
  const pressed = s.state.status === status;
  return el(
    "button",
    {
      type: "button",
      class: `chip chip-status is-${status}`,
      "aria-pressed": String(pressed),
      "aria-label": value === null ? word : `${word}, ${t("ui.picker.images", { count: value })}`,
      title: s.words(`ui.status.hint.${status}`),
      "data-status": status,
      onclick: () => (pressed ? chooseStatus(s, null, t("ui.status.all"), total) : chooseStatus(s, status, word, value)),
    },
    el("span", { text: word, "aria-hidden": "true" }),
    el("span", { class: "review-count", text: value === null ? "" : formatNumber(value), "aria-hidden": "true" }),
  );
}

/**
 * Draw the levels (under "Suggestions to review") and the states (under "Labeled", a type of boxes).
 * @param {Object} s - the state of the filter.
 * @param {boolean} reviewing - "Suggestions to review" is chosen.
 */
function paintChips(s, reviewing) {
  s.levels.hidden = !reviewing;
  s.levels.setAttribute("aria-label", t("ui.review.levels"));
  s.levels.replaceChildren(...(reviewing ? [...LEVEL_CHIPS.map((level) => levelChip(s, level)), ...(s.boxes ? [checkChip(s)] : [])] : []));
  const states = s.boxes && s.state.segment === "labeled";
  s.statuses.hidden = !states;
  s.statuses.setAttribute("aria-label", t("ui.status.group"));
  s.statuses.replaceChildren(...(states ? STATUS_CHIPS.map((status) => statusChip(s, status)) : []));
  paintBatch(s, reviewing);
}

/**
 * Draw "Accept all Likely (whole task)…": under "Suggestions to review", and only while a suggestion is Likely (the
 * Likely chip says 0 otherwise).
 * @param {Object} s - the state of the filter.
 * @param {boolean} reviewing - "Suggestions to review" is open.
 */
function paintBatch(s, reviewing) {
  if (!s.batch) {
    return;
  }
  s.batch.hidden = !reviewing || (count(s, "likely") ?? 0) === 0;
  s.batch.textContent = batchText(s.scope());
  s.batch.title = t("ui.boxbatch.class.hint");
}

/**
 * Draw everything for the current state and counts.
 * @param {Object} s - the state of the filter.
 */
function paint(s) {
  s.segments.setAttribute("aria-label", t("ui.review.segments"));
  s.segments.replaceChildren(...SEGMENTS.map((segment) => segmentButton(s, segment)), s.onEverything ? everythingButton(s) : null);
  const reviewing = s.state.segment === "review" && canReview(s);  // before any suggestion: only "Learn first"
  paintChips(s, reviewing);
  const held = count(s, "held_back") ?? 0;
  s.includeRow.hidden = !reviewing || (held === 0 && !s.state.includeReference);
  s.include.checked = s.state.includeReference;
  s.includeText.textContent = t("ui.review.include", { count: formatNumber(held) });
  s.includeHelp.textContent = t("ui.review.include_help");
  s.includeRow.title = s.includeHelp.textContent;
  s.learnNote.hidden = canReview(s) || s.state.segment === "review";  // there the empty list says it
  s.learnText.textContent = t(s.learning ? "ui.review.learn_running" : s.paused ? "ui.review.learn_paused" : "ui.review.learn_first");
  if (s.learnLink) {
    s.learnLink.textContent = t("ui.review.learn_first_link");
    s.learnLink.hidden = s.learning;  // never asks to start what already runs
  }
  paintLikely(s, reviewing);
  paintSource(s);
  paintOrder(s, s.state.segment !== "review" || reviewing);
}

/**
 * Move between the segments with the arrows, Home and End (the one that is off is skipped).
 * @param {Object} s - the state of the filter.
 * @param {KeyboardEvent} event - the key.
 */
function onSegmentKey(s, event) {
  const keys = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 };
  const enabled = [...SEGMENTS.filter((segment) => segment !== "review" || canReview(s)), ...(s.onEverything ? [ALL] : [])];
  const at = Math.max(0, enabled.indexOf(s.state.segment ?? ALL));
  let next = null;
  if (event.key in keys) {
    next = enabled[(at + keys[event.key] + enabled.length) % enabled.length];
  } else if (event.key === "Home") {
    next = enabled[0];
  } else if (event.key === "End") {
    next = enabled[enabled.length - 1];
  }
  if (next !== null) {
    event.preventDefault();
    event.stopPropagation();
    if (next === ALL) {
      s.onEverything();
    } else {
      change(s, { segment: next, level: next === "review" ? s.state.level : null, status: null });
    }
    s.segments.querySelector(`[data-segment="${next}"]`)?.focus();
  }
}

/**
 * Show new counts (and announce the number to review when it changed).
 * @param {Object} s - the state of the filter.
 * @param {Object|null} next - the `suggestions` block of the summary, or null while unknown.
 * @param {number|null} current - the number of the model the suggestions come from.
 */
function setCounts(s, next, current) {
  s.counts = next;
  s.model = current;
  paint(s);
  if (next && s.announced !== null && s.announced !== next.to_review) {
    s.live.textContent = t("ui.review.announce", { count: formatNumber(next.to_review) });
  }
  s.announced = next ? next.to_review : null;
}

/**
 * Say whether a model has learned (without one, "Suggestions to review" is off, with the reason and a link to Learn in view).
 * @param {Object} s - the state of the filter.
 * @param {boolean} on - true from the first model on.
 */
function setModel(s, on) {
  s.hasModel = on;
  paint(s);
}

/**
 * Offer the suggestions of a newer version (the line of the model changes in place), or stop offering them.
 * @param {Object} s - the state of the filter.
 * @param {number|null} next - the newer version, or null.
 */
function setNewer(s, next) {
  if (next === s.newer) {
    return;
  }
  s.newer = next;
  s.justShown = null;
  if (s.showState === "failed") {
    s.showState = "idle";
  }
  paintSource(s);
}

/**
 * Say why no box is Likely under "Suggestions to review" when the version that suggests could not calibrate the
 * level, and how the level is set; nothing when it could.
 * @param {Object} s - the state of the filter.
 * @param {boolean} reviewing - "Suggestions to review" is chosen.
 */
function paintLikely(s, reviewing) {
  const shown = reviewing && s.boxes && s.likely !== null && s.likely.status !== "calibrated";
  s.likelyNote.hidden = !shown;
  s.likelyNote.textContent = shown ? `${noLikelyText(s.likely)} ${t("ui.review.likely_rule")}` : "";
}

/**
 * Keep the calibration of Likely of the version that suggests (the `likely` of the summary of the suggestions).
 * @param {Object} s - the state of the filter.
 * @param {?{status: string, more_images: ?number, images_left: ?number}} likely - the calibration, or null.
 */
function setLikely(s, likely) {
  s.likely = likely;
  paintLikely(s, s.state.segment === "review");
}

/**
 * Say whether a learning waits or runs for this type: the note before any suggestion then says the suggestions come
 * when it ends, instead of asking to learn first.
 * @param {Object} s - the state of the filter.
 * @param {boolean} on - a learning waits or runs.
 */
function setLearning(s, on) {
  if (s.learning !== on) {
    s.learning = on;
    paint(s);
  }
}

/**
 * Say whether a learning of this type is paused and can go on: the note before any suggestion then asks to resume it.
 * @param {Object} s - the state of the filter.
 * @param {boolean} on - a learning is paused.
 */
function setPaused(s, on) {
  if (s.paused !== on) {
    s.paused = on;
    paint(s);
  }
}

/**
 * Say whether the version shown kept a most useful order (the `order.ready` of the list).
 * @param {Object} s - the state of the filter.
 * @param {boolean|null} ready - false while there is none (the list keeps its usual order), null when unknown.
 */
function setOrderReady(s, ready) {
  if (ready !== s.orderReady) {
    s.orderReady = ready;
    paintOrder(s, s.state.segment !== "review" || canReview(s));
  }
}
