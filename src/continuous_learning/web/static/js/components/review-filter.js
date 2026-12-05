/**
 * The filter of the review, shared by the Label queue and the Data grid: three exclusive segments that add up to
 * the images in scope, **To label | Suggestions to review | Labeled**, each with its count; under "Suggestions to
 * review" a row of level chips with counts (All, Likely, Uncertain, Don't know; icon and word, never a number
 * beside a level word), the toggle "Include images kept to measure (N)" when some are held back, and the line that
 * names the model the suggestions come from. "Show everything" leaves the segments and is a switch: pressed again it returns to the segment the person came from.
 *
 * The line of the model ("From model m3 (current)") has a fixed height and is drawn in every segment once a model
 * exists. When a newer version writes other suggestions, the same line changes in place to "Updated by m4. Show the
 * new suggestions" with a Show button (Shift+N): nothing below it moves and focus is not taken. It is a state of the
 * list, not a message: it has no close button and leaves only with Show.
 *
 * With `ordering` (the Label queue), "To label" and "Suggestions to review" also have the menu **Order**: their
 * usual order (import order, Uncertain first) or "Most useful first", explained in words under it (never a number).
 * When the version shown kept no order yet, a line says that the order is ready after the next learning.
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
import { LEVEL_ICONS, levelText } from "./provenance-chip.js";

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
export const ORDERS = ["default", "useful"];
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
 * @param {Function} [options.onLearn] - called when the person presses "Go to Learn" (under "Suggestions to review"
 *   while no model has learned); the link is not drawn without it.
 * @returns {Object} the filter: `element`, `set(state)`, `state()`, `setCounts(counts, model)`, `setModel(hasModel)`,
 *   `setNewer(model)`, `setOrderReady(ready)`, `show()` (as the Show button) and `refresh()` (texts again).
 */
export function createReviewFilter({ onChange, onEverything = null, boxes = false, onShow = null, ordering = false, onLearn = null }) {
  /** @type {ReviewState} */
  let state = { segment: "to_label", level: null, includeReference: false, status: null, order: "default" };
  /** The segment (with its level and state) the person was on before "Show everything": the button goes back to it. */
  let beforeEverything = { segment: "to_label", level: null, status: null };
  /** False when the list asked for the most useful order and the version shown kept none (null: not known). */
  let orderReady = null;
  let counts = null;
  let model = null;
  let hasModel = true;
  let announced = null;
  /** The newer version that wrote other suggestions (the line offers Show), or null. */
  let newer = null;
  /** "idle", "showing" (Show pressed, the list is loading) or "failed". */
  let showState = "idle";
  /** The version just shown with Show: the line says so to a screen reader once. */
  let justShown = null;
  const segments = el("div", { class: "segmented review-segments", role: "radiogroup" });
  // the reason "Suggestions to review" is off, in view (a title does not show on a phone or to the keyboard)
  const learnText = el("span");
  const learnLink = onLearn ? el("button", { type: "button", class: "btn btn-link btn-sm", onclick: () => onLearn() }) : null;
  const learnNote = el("p", { class: "muted review-learn-first", id: "review-learn-first" }, learnText, " ", learnLink);
  const levels = el("div", { class: "review-levels", role: "group" });
  const statuses = el("div", { class: "review-statuses", role: "group" });
  const statusNote = el("p", { class: "muted review-status-note" });
  const noteText = el("span");
  const noteClose = el("button", { type: "button", class: "btn btn-link btn-sm", onclick: () => dismissNote() });
  statusNote.append(noteText, " ", noteClose);
  const include = el("input", { type: "checkbox", class: "review-include-box" });
  const includeText = el("span");
  const includeHelp = el("span", { class: "muted review-include-help sr-only" });
  const includeRow = el("label", { class: "check review-include" }, include, includeText, includeHelp);
  const source = el("div", { class: "review-source", role: "status", "aria-live": "polite", "aria-atomic": "true" });
  const everything = onEverything ? el("button", { type: "button", class: "btn btn-ghost btn-sm review-everything", onclick: () => toggleEverything() }) : null;
  const live = el("p", { class: "sr-only", role: "status", "aria-live": "polite" });
  const orderSelect = el("select", { class: "input review-order-select", id: "review-order", onchange: () => chooseOrder(orderSelect.value) });
  const orderLabel = el("label", { class: "review-order-label", for: "review-order" });
  const orderInfo = el("button", { type: "button", class: "btn btn-ghost btn-icon btn-sm review-order-info", "aria-controls": "review-order-help", "aria-expanded": "false", onclick: () => toggleOrderHelp() }, icon("help"));
  const orderBox = el("div", { class: "review-order" }, orderLabel, orderSelect, orderInfo);
  const orderHelp = el("div", { class: "muted review-order-help", id: "review-order-help" });
  /** True while the person has the explanation of the orders open (the button next to the menu). */
  let helpOpen = false;
  // one row from 1280 px (the two rows are dissolved by the CSS), two on narrow screens: the segments with the order,
  // and (when there is something to say) the levels or the states and the toggle of the images kept to measure; the
  // model line is the tooltip of the segment unless a newer one is offered
  const lower = el("div", { class: "review-row review-row-lower" }, levels, statuses);
  const element = el("div", { class: "review-filter" }, el("div", { class: "review-row review-row-upper" }, segments, orderBox, includeRow, everything), learnNote, lower, statusNote, orderHelp, source, live);

  /**
   * Apply a change the person made.
   * @param {Partial<ReviewState>} next - what changes.
   */
  function change(next) {
    state = { ...state, ...next };
    paint();
    onChange({ ...state });
  }

  /**
   * "Show everything" is a switch: pressed again, it goes back to the segment the person came from.
   */
  function toggleEverything() {
    if (state.segment === null) {
      change({ ...beforeEverything });
      return;
    }
    beforeEverything = { segment: state.segment, level: state.level, status: state.status };
    onEverything();
  }

  /**
   * Change the order of the list (the menu Order) and say so to a screen reader.
   * @param {string} order - "default" or "useful".
   */
  function chooseOrder(order) {
    orderReady = null;
    change({ order });
    live.textContent = t(order === "useful" ? "ui.review.order.announce_useful" : "ui.review.order.announce_default");
  }

  /**
   * Open or close the explanation of the two orders (it is closed until the person asks, so the filter stays small).
   */
  function toggleOrderHelp() {
    helpOpen = !helpOpen;
    paintOrder();
  }

  /**
   * Draw the menu Order, its explanation button and the explanation (one sentence per option, in words).
   */
  function paintOrder() {
    const shown = ordering && ORDERED_SEGMENTS.includes(state.segment);
    orderBox.hidden = !shown;
    const notReady = orderReady === false && state.order === "useful";
    orderHelp.hidden = !shown || !(helpOpen || notReady);
    orderInfo.setAttribute("aria-expanded", String(helpOpen));
    if (!shown) {
      return;
    }
    const label = t("ui.review.order.info");
    orderInfo.setAttribute("aria-label", label);
    orderInfo.title = label;
    orderLabel.textContent = t("ui.review.order.label");
    orderSelect.replaceChildren(
      ...ORDERS.map((order) => el("option", { value: order, text: t(`ui.review.order.${order === "useful" ? "useful" : state.segment}`) })),
    );
    orderSelect.value = state.order;
    const usual = state.segment === "to_label" ? "to_label" : "review";
    const lines = [el("p", {}, t(`ui.review.order.help_${usual}`)), el("p", {}, t("ui.review.order.help_useful"))];
    if (notReady) {
      lines.push(el("p", {}, t("ui.review.order.not_ready")));
    }
    orderHelp.replaceChildren(...lines);
    for (const option of orderSelect.options) {
      option.title = t(`ui.review.order.help_${option.value === "useful" ? "useful" : usual}`);
    }
  }

  /**
   * Give a count of the summary, or null while it is not known.
   * @param {string} key - the key of the `suggestions` block.
   * @returns {number|null} the count.
   */
  function count(key) {
    return counts ? (counts[key] ?? 0) : null;
  }

  /**
   * Build one segment.
   * @param {string} segment - its id.
   * @returns {HTMLElement} the radio button.
   */
  function segmentButton(segment) {
    const chosen = state.segment === segment;
    const disabled = segment === "review" && !hasModel;
    const value = count(SEGMENT_COUNTS[segment]);
    return el(
      "button",
      {
        type: "button",
        role: "radio",
        class: `review-segment is-${segment}`,
        "aria-checked": String(chosen),
        tabindex: chosen || disabled || (state.segment === null && segment === "to_label") ? "0" : "-1",  // the one that is off stays reachable: it says why
        "aria-disabled": disabled ? "true" : null,
        "aria-describedby": disabled ? "review-learn-first" : null,
        title: disabled ? null : segment === "labeled" ? t("ui.review.segment_hint.labeled") : null,
        "data-segment": segment,
        onclick: () => (disabled ? null : change({ segment, level: segment === "review" ? state.level : null, status: null })),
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
   * Build one level chip.
   * @param {string|null} level - the level, or null for all of them.
   * @returns {HTMLElement} the chip.
   */
  function levelChip(level) {
    const value = count(level === null ? "to_review" : level);
    const word = level === null ? t("ui.review.level_all") : levelText(level);
    return el(
      "button",
      {
        type: "button",
        class: `chip chip-level ${level === null ? "is-all" : `is-${level}`}`,
        "aria-pressed": String(state.level === level),
        "aria-label": value === null ? word : t("ui.review.level_count", { level: word, count: formatNumber(value) }),
        "data-level": level ?? "all",
        onclick: () => change({ level }),
      },
      level === null ? null : el("span", { class: "suggest-icon", "aria-hidden": "true" }, icon(LEVEL_ICONS[level])),
      el("span", { class: "chip-level-word", text: word, "aria-hidden": "true" }),
      el("span", { class: "review-count", text: value === null ? "" : formatNumber(value), "aria-hidden": "true" }),
    );
  }

  /**
   * Build the chip "Check" of a type of boxes: the images marked as having no object where a version found a box.
   * @returns {HTMLElement} the chip.
   */
  function checkChip() {
    const value = count(CHECK);
    const word = t("ui.review.check");
    return el(
      "button",
      {
        type: "button",
        class: "chip chip-level is-check",
        "aria-pressed": String(state.level === CHECK),
        "aria-label": value === null ? word : t("ui.review.level_count", { level: word, count: formatNumber(value) }),
        title: t("ui.review.check_hint"),
        "data-level": CHECK,
        onclick: () => change({ level: CHECK }),
      },
      el("span", { class: "suggest-icon", "aria-hidden": "true" }, icon("warning")),
      el("span", { class: "chip-level-word", text: word, "aria-hidden": "true" }),
      el("span", { class: "review-count", text: value === null ? "" : formatNumber(value), "aria-hidden": "true" }),
    );
  }

  /**
   * Hide the note about what the states teach, for good in this browser.
   */
  function dismissNote() {
    writeSetting(NOTE_KEY, "yes");
    paint();
  }

  /**
   * Build one chip of the states under "Labeled".
   * @param {string|null} status - the state, or null for all of them.
   * @returns {HTMLElement} the chip.
   */
  function statusChip(status) {
    const value = counts?.status ? (status === null ? STATUS_CHIPS.reduce((sum, key) => sum + (counts.status[key] ?? 0), 0) : (counts.status[status] ?? 0)) : null;
    const word = t(status === null ? "ui.status.all" : `ui.status.${status}`);
    return el(
      "button",
      {
        type: "button",
        class: `chip chip-status ${status === null ? "is-all" : `is-${status}`}`,
        "aria-pressed": String(state.status === status),
        "aria-label": value === null ? word : `${word}, ${t("ui.picker.images", { count: value })}`,
        title: status === null ? null : t(`ui.status.hint.${status}`),
        "data-status": status ?? "all",
        onclick: () => {
          change({ status });
          live.textContent = value === null ? "" : t("ui.status.live", { state: word, count: value });
        },
      },
      el("span", { text: word, "aria-hidden": "true" }),
      el("span", { class: "review-count", text: value === null ? "" : formatNumber(value), "aria-hidden": "true" }),
    );
  }

  /**
   * Draw everything for the current state and counts.
   */
  function paint() {
    segments.setAttribute("aria-label", t("ui.review.segments"));
    segments.replaceChildren(...SEGMENTS.map(segmentButton));
    const reviewing = state.segment === "review";
    levels.hidden = !reviewing;
    levels.setAttribute("aria-label", t("ui.review.levels"));
    levels.replaceChildren(...(reviewing ? [levelChip(null), ...LEVEL_CHIPS.map(levelChip), ...(boxes ? [checkChip()] : [])] : []));
    const states = boxes && state.segment === "labeled";
    statuses.hidden = !states;
    statuses.setAttribute("aria-label", t("ui.status.group"));
    statuses.replaceChildren(...(states ? [statusChip(null), ...STATUS_CHIPS.map(statusChip)] : []));
    statusNote.hidden = !states || readSetting(NOTE_KEY, "no") === "yes";
    noteText.textContent = t("ui.status.note");
    noteClose.textContent = t("ui.status.dismiss");
    const held = count("held_back") ?? 0;
    includeRow.hidden = !reviewing || (held === 0 && !state.includeReference);
    include.checked = state.includeReference;
    includeText.textContent = t("ui.review.include", { count: formatNumber(held) });
    includeHelp.textContent = t("ui.review.include_help");
    includeRow.title = includeHelp.textContent;
    learnNote.hidden = hasModel;
    learnText.textContent = t("ui.review.learn_first");
    if (learnLink) {
      learnLink.textContent = t("ui.review.learn_first_link");
    }
    paintSource();
    paintOrder();
    if (everything) {
      everything.textContent = t("ui.review.everything");
      everything.setAttribute("aria-pressed", String(state.segment === null));
    }
  }

  /**
   * Draw the line of the model: the version the suggestions come from, or the offer to show a newer one.
   */
  function paintSource() {
    source.hidden = model === null && newer === null;
    source.classList.toggle("is-newer", newer !== null);
    source.classList.toggle("is-quiet", newer === null);  // "From model m3 (current)" is the tooltip of the segment
    const reviewSegment = segments.querySelector(".is-review:not([aria-disabled])");
    if (reviewSegment) {
      reviewSegment.title = model === null ? "" : t("ui.review.source", { model });
    }
    if (newer === null) {
      const said = justShown === null ? [] : [el("span", { class: "sr-only", text: t("ui.review.newer.shown", { model: justShown }) })];
      source.replaceChildren(...said, el("span", { class: "review-source-text", text: model === null ? "" : t("ui.review.source", { model }) }));
      return;
    }
    const failed = showState === "failed";
    const showing = showState === "showing";
    const button = el(
      "button",
      {
        type: "button",
        class: "btn btn-secondary btn-sm review-show",
        disabled: showing,
        "aria-keyshortcuts": "Shift+N",
        title: failed ? null : t("ui.review.newer.key"),
        onclick: () => show(),
      },
      showing ? el("span", { class: "review-show-spin", "aria-hidden": "true" }, icon("spinner")) : null,
      el("span", { text: t(failed ? "ui.retry" : showing ? "ui.review.newer.showing" : "ui.review.newer.show") }),
      failed || showing ? null : el("kbd", { class: "review-show-key", text: t("ui.review.newer.key"), "aria-hidden": "true" }),
    );
    source.replaceChildren(
      el("span", { class: "review-source-icon", "aria-hidden": "true" }, icon(failed ? "warning" : "info")),
      el("span", { class: "review-source-text", text: failed ? t("ui.review.newer.failed") : t("ui.review.newer.text", { model: newer }) }),
      button,
    );
  }

  /**
   * Show the suggestions of the newer version (the Show button, or Shift+N): the page reloads the list in place.
   * @returns {Promise<void>} resolves when the page answered.
   */
  async function show() {
    if (newer === null || showState === "showing" || !onShow) {
      return;
    }
    const shown = newer;
    showState = "showing";
    paintSource();
    try {
      await onShow(shown);
      showState = "idle";
      justShown = shown;
      if (newer === shown) {
        newer = null;
      }
      model = shown;
    } catch (error) {
      showState = "failed";
    }
    paintSource();
  }

  include.addEventListener("change", () => change({ includeReference: include.checked }));
  segments.addEventListener("keydown", (event) => {
    const keys = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 };
    const enabled = SEGMENTS.filter((segment) => segment !== "review" || hasModel);
    const at = Math.max(0, enabled.indexOf(state.segment));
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
      change({ segment: next, level: next === "review" ? state.level : null, status: null });
      segments.querySelector(`[data-segment="${next}"]`)?.focus();
    }
  });
  paint();

  return {
    element,
    /**
     * Show a state without calling `onChange`.
     * @param {ReviewState} next - the state.
     */
    set(next) {
      state = { ...state, ...next };
      paint();
    },
    state: () => ({ ...state }),
    /**
     * Show new counts (and announce the number to review when it changed).
     * @param {Object|null} next - the `suggestions` block of the summary, or null while unknown.
     * @param {number|null} [current] - the number of the model the suggestions come from.
     */
    setCounts(next, current = null) {
      counts = next;
      model = current;
      paint();
      if (next && announced !== null && announced !== next.to_review) {
        live.textContent = t("ui.review.announce", { count: formatNumber(next.to_review) });
      }
      announced = next ? next.to_review : null;
    },
    /**
     * Say whether a model has learned (without one, "Suggestions to review" is off, with the reason and a link to Learn in view).
     * @param {boolean} on - true from the first model on.
     */
    setModel(on) {
      hasModel = on;
      paint();
    },
    /**
     * Offer the suggestions of a newer version (the line of the model changes in place), or stop offering them.
     * @param {number|null} next - the newer version, or null.
     */
    setNewer(next) {
      if (next === newer) {
        return;
      }
      newer = next;
      justShown = null;
      if (showState === "failed") {
        showState = "idle";
      }
      paintSource();
    },
    /**
     * Say whether the version shown kept a most useful order (the `order.ready` of the list).
     * @param {boolean|null} ready - false while there is none (the list keeps its usual order), null when unknown.
     */
    setOrderReady(ready) {
      if (ready === orderReady) {
        return;
      }
      orderReady = ready;
      paintOrder();
    },
    /** The newer version offered, or null. */
    newer: () => newer,
    show,
    refresh: paint,
  };
}
