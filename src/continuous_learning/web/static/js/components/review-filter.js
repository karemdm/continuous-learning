/**
 * The filter of the review, shared by the Label queue and the Data grid: three exclusive segments that add up to
 * the images in scope, **To label | Suggestions to review | Labeled**, each with its count; under "Suggestions to
 * review" a row of level chips with counts (All, Likely, Uncertain, Don't know; icon and word, never a number
 * beside a level word), the toggle "Include images kept to measure (N)" when some are held back, and the line that
 * names the model the suggestions come from. "Show everything" leaves the segments, and so does the segment on screen pressed again.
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
 * @module components/review-filter
 */

import { el } from "../shell/dom.js";
import { formatNumber } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { icon } from "../shell/icons.js";
import { CHECK } from "../shell/image-filter.js";
import { readSetting, writeSetting } from "../shell/store.js";
import { createPopover } from "./popover.js";
import { LEVEL_ICONS, levelText } from "./provenance-chip.js";
import { orphanParts } from "./review-orphans.js";

/** The segments, in the order they are drawn. */
export const SEGMENTS = ["to_label", "review", "labeled"];
/** The level chips, in the order they are drawn (the queue itself is ordered Uncertain, Don't know, Likely). */
const LEVEL_CHIPS = ["likely", "uncertain", "dont_know"];
/** The states under "Labeled" for a type of boxes, in the order they are drawn (the first chip, All, has none). */
const STATUS_CHIPS = ["in_progress", "complete", "no_object"];
const NOTE_KEY = "status_note_dismissed";
/** The count of the summary block for each segment. */
const SEGMENT_COUNTS = { to_label: "to_label", review: "to_review", labeled: "labeled" };

/**
 * @typedef {Object} ReviewState
 * @property {"to_label"|"review"|"labeled"|null} segment - the segment shown, or null for everything (or a class).
 * @property {string|null} level - the level of "Suggestions to review", or null for all of them.
 * @property {boolean} includeReference - true to include the images held back because they are kept to measure.
 * @property {"in_progress"|"complete"|"no_object"|null} status - under "Labeled" of a type of boxes: the state shown,
 *   or null for all of them.
 * @property {"default"|"useful"} order - the order of "To label" and "Suggestions to review" (with `ordering`).
 */

/** The orders of the menu Order, the usual one first. */
const ORDERS = ["default", "useful"];
/** The segments that have the menu Order. */
const ORDERED_SEGMENTS = ["to_label", "review"];

/**
 * Create the filter.
 * @param {Object} options - how it works.
 * @param {Function} options.onChange - called with the new `ReviewState` when the person changes it.
 * @param {Function} [options.onEverything] - called when the person presses "Show everything" (no link without it).
 * @param {boolean} [options.boxes=false] - a type of boxes: "Labeled" opens a row of states (All, In progress, Complete,
 *   No object) with counts (`status` of the summary), and "Suggestions to review" has the chip Check after the levels
 *   (the images marked as having no object where a version found a box, `check` of the summary).
 * @param {Function} [options.onShow] - called when the person presses Show on the line of a newer version; it returns a
 *   promise that rejects when the new suggestions could not be loaded.
 * @param {boolean} [options.ordering=false] - draw the menu Order in "To label" and "Suggestions to review".
 * @param {Function} [options.words] - translates a text key (`wordsFor` of `shape-words.js` says shapes, not boxes, in a
 *   segmentation type); it words the hints of the tab Labeled and of the states.
 * @param {Function} [options.onLearn] - called when the person presses "Go to Learn" (under "Suggestions to review"
 *   while no model has learned); the link is not drawn without it.
 * @param {Function} [options.onClear] - called with the number of images to review when the person presses Clear
 *   suggestions, on the line of the model when the version of the suggestions no longer exists (`orphaned` of the
 *   summary); the button is not drawn without it.
 * @returns {Object} the filter: `element`, `set(state)`, `state()`, `setCounts(counts, model)`, `setModel(hasModel)`,
 *   `setNewer(model)`, `setOrderReady(ready)`, `show()` (as the Show button) and `refresh()` (texts again).
 */
export function createReviewFilter({ onChange, onEverything = null, boxes = false, onShow = null, ordering = false, onLearn = null, onClear = null, words = t }) {
  const s = createState({ onChange, onEverything, boxes, onShow, ordering, onLearn, onClear, words });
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
    newer: () => s.newer,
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
    announced: null,
    newer: null,
    showState: "idle",
    justShown: null,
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
  s.statuses = el("div", { class: "review-statuses", role: "group" });
  s.noteText = el("span");
  s.noteClose = el("button", { type: "button", class: "btn btn-link btn-sm", onclick: () => dismissNote(s) });
  s.statusNote = el("p", { class: "muted review-status-note" }, s.noteText, " ", s.noteClose);
  s.include = el("input", { type: "checkbox", class: "review-include-box" });
  s.includeText = el("span");
  s.includeHelp = el("span", { class: "muted review-include-help sr-only" });
  s.includeRow = el("label", { class: "check review-include" }, s.include, s.includeText, s.includeHelp);
  s.source = el("div", { class: "review-source", role: "status", "aria-live": "polite", "aria-atomic": "true" });
  s.everything = s.onEverything ? el("button", { type: "button", class: "btn btn-ghost btn-sm review-everything", onclick: () => s.onEverything() }) : null;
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
  // model line is the tooltip of the segment unless a newer one is offered
  const upper = el("div", { class: "review-row review-row-upper" }, s.segments, s.orderBox, s.includeRow, s.everything);
  const lower = el("div", { class: "review-row review-row-lower" }, s.levels, s.statuses);
  s.element = el("div", { class: "review-filter" }, upper, s.learnNote, lower, s.statusNote, s.source, s.live);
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
 * @param {string} order - "default" or "useful".
 */
function chooseOrder(s, order) {
  s.orderReady = null;
  change(s, { order });
  s.live.textContent = t(order === "useful" ? "ui.review.order.announce_useful" : "ui.review.order.announce_default");
}

/**
 * Draw the menu Order, its explanation button and the explanation (one sentence per option, in words).
 * @param {Object} s - the state of the filter.
 */
function paintOrder(s) {
  const shown = s.ordering && ORDERED_SEGMENTS.includes(s.state.segment);
  s.orderBox.hidden = !shown;
  const notReady = s.orderReady === false && s.state.order === "useful";
  s.orderInfo.classList.toggle("is-marked", notReady);  // the popover has a word on the order not ready yet
  if (!shown) {
    s.orderPopover.close(false);
    return;
  }
  const label = t("ui.review.order.info");
  s.orderInfo.setAttribute("aria-label", label);
  s.orderInfo.title = label;
  s.orderLabel.textContent = t("ui.review.order.label");
  s.orderSelect.replaceChildren(
    ...ORDERS.map((order) => el("option", { value: order, text: t(`ui.review.order.${order === "useful" ? "useful" : s.state.segment}`) })),
  );
  s.orderSelect.value = s.state.order;
  const usual = s.state.segment === "to_label" ? "to_label" : "review";
  const lines = [el("p", {}, t(`ui.review.order.help_${usual}`)), el("p", {}, t("ui.review.order.help_useful"))];
  if (notReady) {
    lines.push(el("p", {}, t("ui.review.order.not_ready")));
  }
  s.orderHelp.replaceChildren(...lines);
  for (const option of s.orderSelect.options) {
    option.title = t(`ui.review.order.help_${option.value === "useful" ? "useful" : usual}`);
  }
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
 * Tell whether there are suggestions to review: a model learned, or images still hold suggestions (also from a
 * version that no longer exists).
 * @param {Object} s - the state of the filter.
 * @returns {boolean} true when "Suggestions to review" is on.
 */
function canReview(s) {
  return s.hasModel || (count(s, "to_review") ?? 0) + (count(s, "held_back") ?? 0) > 0;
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
      tabindex: chosen || disabled || (s.state.segment === null && segment === "to_label") ? "0" : "-1",  // the one that is off stays reachable: it says why
      "aria-disabled": disabled ? "true" : null,
      "aria-describedby": disabled ? "review-learn-first" : null,
      title: disabled ? null : segment === "labeled" ? s.words(s.boxes ? "ui.review.segment_hint.labeled" : "ui.review.segment_hint.labeled_image") : null,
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
 * Build one level chip.
 * @param {Object} s - the state of the filter.
 * @param {string|null} level - the level, or null for all of them.
 * @returns {HTMLElement} the chip.
 */
function levelChip(s, level) {
  const value = count(s, level === null ? "to_review" : level);
  const word = level === null ? t("ui.review.level_all") : levelText(level);
  return el(
    "button",
    {
      type: "button",
      class: `chip chip-level ${level === null ? "is-all" : `is-${level}`}`,
      "aria-pressed": String(s.state.level === level),
      "aria-label": value === null ? word : t("ui.review.level_count", { level: word, count: formatNumber(value) }),
      "data-level": level ?? "all",
      onclick: () => change(s, { level }),
    },
    level === null ? null : el("span", { class: "suggest-icon", "aria-hidden": "true" }, icon(LEVEL_ICONS[level])),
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
      onclick: () => change(s, { level: CHECK }),
    },
    el("span", { class: "suggest-icon", "aria-hidden": "true" }, icon("warning")),
    el("span", { class: "chip-level-word", text: word, "aria-hidden": "true" }),
    el("span", { class: "review-count", text: value === null ? "" : formatNumber(value), "aria-hidden": "true" }),
  );
}

/**
 * Hide the note about what the states teach, for good in this browser.
 * @param {Object} s - the state of the filter.
 */
function dismissNote(s) {
  writeSetting(NOTE_KEY, "yes");
  paint(s);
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
 * Build one chip of the states under "Labeled".
 * @param {Object} s - the state of the filter.
 * @param {string|null} status - the state, or null for all of them.
 * @returns {HTMLElement} the chip.
 */
function statusChip(s, status) {
  const counts = s.counts;
  const value = counts?.status ? (status === null ? STATUS_CHIPS.reduce((sum, key) => sum + (counts.status[key] ?? 0), 0) : (counts.status[status] ?? 0)) : null;
  const word = t(status === null ? "ui.status.all" : `ui.status.${status}`);
  return el(
    "button",
    {
      type: "button",
      class: `chip chip-status ${status === null ? "is-all" : `is-${status}`}`,
      "aria-pressed": String(s.state.status === status),
      "aria-label": value === null ? word : `${word}, ${t("ui.picker.images", { count: value })}`,
      title: status === null ? null : s.words(`ui.status.hint.${status}`),
      "data-status": status ?? "all",
      onclick: () => chooseStatus(s, status, word, value),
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
  s.levels.replaceChildren(...(reviewing ? [levelChip(s, null), ...LEVEL_CHIPS.map((level) => levelChip(s, level)), ...(s.boxes ? [checkChip(s)] : [])] : []));
  const states = s.boxes && s.state.segment === "labeled";
  s.statuses.hidden = !states;
  s.statuses.setAttribute("aria-label", t("ui.status.group"));
  s.statuses.replaceChildren(...(states ? [statusChip(s, null), ...STATUS_CHIPS.map((status) => statusChip(s, status))] : []));
  s.statusNote.hidden = !states || readSetting(NOTE_KEY, "no") === "yes";
  s.noteText.textContent = t("ui.status.note");
  s.noteClose.textContent = t("ui.status.dismiss");
}

/**
 * Draw everything for the current state and counts.
 * @param {Object} s - the state of the filter.
 */
function paint(s) {
  s.segments.setAttribute("aria-label", t("ui.review.segments"));
  s.segments.replaceChildren(...SEGMENTS.map((segment) => segmentButton(s, segment)));
  const reviewing = s.state.segment === "review";
  paintChips(s, reviewing);
  const held = count(s, "held_back") ?? 0;
  s.includeRow.hidden = !reviewing || (held === 0 && !s.state.includeReference);
  s.include.checked = s.state.includeReference;
  s.includeText.textContent = t("ui.review.include", { count: formatNumber(held) });
  s.includeHelp.textContent = t("ui.review.include_help");
  s.includeRow.title = s.includeHelp.textContent;
  s.learnNote.hidden = canReview(s);
  s.learnText.textContent = t("ui.review.learn_first");
  if (s.learnLink) {
    s.learnLink.textContent = t("ui.review.learn_first_link");
  }
  paintSource(s);
  paintOrder(s);
  if (s.everything) {
    s.everything.textContent = t("ui.review.everything");
    s.everything.setAttribute("aria-pressed", String(s.state.segment === null));
  }
}

/**
 * Build the Show button of the line of a newer version.
 * @param {Object} s - the state of the filter.
 * @param {boolean} failed - the last Show failed (the button says Retry).
 * @param {boolean} showing - the list is loading.
 * @returns {HTMLElement} the button.
 */
function showButton(s, failed, showing) {
  return el(
    "button",
    {
      type: "button",
      class: "btn btn-secondary btn-sm review-show",
      disabled: showing,
      "aria-keyshortcuts": "Shift+N",
      title: failed ? null : t("ui.review.newer.key_help", { key: t("ui.review.newer.key") }),
      onclick: () => show(s),
    },
    showing ? el("span", { class: "review-show-spin", "aria-hidden": "true" }, icon("spinner")) : null,
    el("span", { text: t(failed ? "ui.retry" : showing ? "ui.review.newer.showing" : "ui.review.newer.show") }),
    failed || showing ? null : el("kbd", { class: "review-show-key", text: t("ui.review.newer.key"), "aria-hidden": "true" }),
  );
}

/**
 * Draw the line of the model: the version the suggestions come from, the offer to show a newer one, or (in
 * "Suggestions to review") that their version no longer exists, with Clear suggestions.
 * @param {Object} s - the state of the filter.
 */
function paintSource(s) {
  const { model, newer } = s;
  // suggestions whose version no longer exists: the line says so in "Suggestions to review", with Clear suggestions
  const orphaned = newer === null && Boolean(s.counts?.orphaned) && s.state.segment === "review";
  s.source.hidden = model === null && newer === null && !orphaned;
  s.source.classList.toggle("is-newer", newer !== null || orphaned);
  s.source.classList.toggle("is-quiet", newer === null && !orphaned);  // "From model m3 (current)" is the tooltip of the segment
  const reviewSegment = s.segments.querySelector(".is-review:not([aria-disabled])");
  if (reviewSegment) {
    reviewSegment.title = s.counts?.orphaned ? t("ui.review.orphaned.text") : model === null ? "" : t("ui.review.source", { model });
  }
  if (orphaned) {
    s.source.replaceChildren(...orphanParts(s.onClear, s.counts.to_review ?? 0));
    return;
  }
  if (newer === null) {
    const said = s.justShown === null ? [] : [el("span", { class: "sr-only", text: t("ui.review.newer.shown", { model: s.justShown }) })];
    s.source.replaceChildren(...said, el("span", { class: "review-source-text", text: model === null ? "" : t("ui.review.source", { model }) }));
    return;
  }
  const failed = s.showState === "failed";
  const said = failed ? t("ui.review.newer.failed") : t("ui.review.newer.text", { model: newer });
  s.source.replaceChildren(
    el("span", { class: "review-source-icon", "aria-hidden": "true" }, icon(failed ? "warning" : "info")),
    el("span", { class: "review-source-text", text: said, title: said }),  // the title: the line can end in an ellipsis
    showButton(s, failed, s.showState === "showing"),
  );
}

/**
 * Show the suggestions of the newer version (the Show button, or Shift+N): the page reloads the list in place.
 * @param {Object} s - the state of the filter.
 * @returns {Promise<void>} resolves when the page answered.
 */
async function show(s) {
  if (s.newer === null || s.showState === "showing" || !s.onShow) {
    return;
  }
  const shown = s.newer;
  s.showState = "showing";
  paintSource(s);
  try {
    await s.onShow(shown);
    s.showState = "idle";
    s.justShown = shown;
    if (s.newer === shown) {
      s.newer = null;
    }
    s.model = shown;
  } catch (error) {
    s.showState = "failed";
  }
  paintSource(s);
}

/**
 * Move between the segments with the arrows, Home and End (the one that is off is skipped).
 * @param {Object} s - the state of the filter.
 * @param {KeyboardEvent} event - the key.
 */
function onSegmentKey(s, event) {
  const keys = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 };
  const enabled = SEGMENTS.filter((segment) => segment !== "review" || canReview(s));
  const at = Math.max(0, enabled.indexOf(s.state.segment));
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
    change(s, { segment: next, level: next === "review" ? s.state.level : null, status: null });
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
 * Say whether the version shown kept a most useful order (the `order.ready` of the list).
 * @param {Object} s - the state of the filter.
 * @param {boolean|null} ready - false while there is none (the list keeps its usual order), null when unknown.
 */
function setOrderReady(s, ready) {
  if (ready !== s.orderReady) {
    s.orderReady = ready;
    paintOrder(s);
  }
}
