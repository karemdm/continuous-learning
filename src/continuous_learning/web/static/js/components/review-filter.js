/**
 * The filter of the review, shared by the Label queue and the Data grid: three exclusive segments that add up to
 * the images in scope, **To label | Suggestions to review | Labeled**, each with its count; under "Suggestions to
 * review" a row of level chips with counts (All, Likely, Uncertain, Don't know; icon and word, never a number
 * beside a level word), the toggle "Include images kept to measure (N)" when some are held back, and the line that
 * names the model the suggestions come from. "Show everything" leaves the segments.
 *
 * The segments are a radiogroup (arrow keys move, Home and End jump); a change of the counts is announced politely.
 * It only draws and reports: the page reads the counts (`GET .../labels/summary`, block `suggestions`) and the list.
 * @module components/review-filter
 */

import { el } from "../shell/dom.js";
import { formatNumber } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { icon } from "../shell/icons.js";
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
 */

/**
 * Create the filter.
 * @param {Object} options - how it works.
 * @param {Function} options.onChange - called with the new `ReviewState` when the person changes it.
 * @param {Function} [options.onEverything] - called when the person presses "Show everything" (no link without it).
 * @param {boolean} [options.boxes=false] - a type of boxes: "Labeled" opens a row of states (All, In progress, Complete,
 *   No object) with counts (`status` of the summary).
 * @returns {Object} the filter: `element`, `set(state)`, `state()`, `setCounts(counts, model)`, `setModel(hasModel)`
 *   and `refresh()` (texts again).
 */
export function createReviewFilter({ onChange, onEverything = null, boxes = false }) {
  /** @type {ReviewState} */
  let state = { segment: "to_label", level: null, includeReference: false, status: null };
  let counts = null;
  let model = null;
  let hasModel = true;
  let announced = null;
  const segments = el("div", { class: "segmented review-segments", role: "radiogroup" });
  const levels = el("div", { class: "review-levels", role: "group" });
  const statuses = el("div", { class: "review-statuses", role: "group" });
  const statusNote = el("p", { class: "muted review-status-note" });
  const noteText = el("span");
  const noteClose = el("button", { type: "button", class: "btn btn-link btn-sm", onclick: () => dismissNote() });
  statusNote.append(noteText, " ", noteClose);
  const include = el("input", { type: "checkbox", class: "review-include-box" });
  const includeText = el("span");
  const includeHelp = el("span", { class: "muted review-include-help" });
  const includeRow = el("label", { class: "check review-include" }, include, includeText, includeHelp);
  const source = el("p", { class: "muted review-source" });
  const everything = onEverything ? el("button", { type: "button", class: "btn btn-link btn-sm review-everything", onclick: () => onEverything() }) : null;
  const live = el("p", { class: "sr-only", role: "status", "aria-live": "polite" });
  const element = el("div", { class: "review-filter" }, el("div", { class: "review-row" }, segments, everything), levels, statuses, statusNote, includeRow, source, live);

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
        tabindex: chosen || (state.segment === null && segment === "to_label") ? "0" : "-1",
        disabled,
        title: disabled ? t("ui.review.learn_first") : null,
        "data-segment": segment,
        onclick: () => change({ segment, level: segment === "review" ? state.level : null, status: null }),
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
    levels.replaceChildren(...(reviewing ? [levelChip(null), ...LEVEL_CHIPS.map(levelChip)] : []));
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
    source.hidden = !reviewing || model === null;
    source.textContent = model === null ? "" : t("ui.review.source", { model });
    if (everything) {
      everything.textContent = t("ui.review.everything");
      everything.setAttribute("aria-pressed", String(state.segment === null));
    }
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
     * Say whether a model has learned (without one, "Suggestions to review" is disabled with the reason).
     * @param {boolean} on - true from the first model on.
     */
    setModel(on) {
      hasModel = on;
      paint();
    },
    refresh: paint,
  };
}
