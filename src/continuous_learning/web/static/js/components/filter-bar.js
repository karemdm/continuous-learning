/**
 * The filters of an image list: one segmented control (All, Unlabeled, Labeled and, in Data, Reference), the class
 * filter (`class-filter.js`: "+ Class", a chip per class, "Clear") and, once a model has learned, a segmented control
 * for the suggestion levels. The classes combine with the segment of the review that the page shows. Used by the Data grid and the
 * Label queue, so both filter the same way. The two groups of a type of boxes (what is shown, and the status of the
 * boxes) are told apart by a divider and a caption, and filter together. In a narrow panel (`compact`, the Label
 * queue) the groups are one "Show" select with every choice, so the filters cost one row.
 * @module components/filter-bar
 */

import { el } from "../shell/dom.js";
import { formatNumber } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { ALL, withClassIds } from "../shell/image-filter.js";
import { CLASSIFICATION } from "../shell/types.js";
import { createClassFilter } from "./class-filter.js";
import { LEVELS, LEVEL_ICONS, levelText } from "./provenance-chip.js";
import { icon } from "../shell/icons.js";

/** The states of an image of boxes, as the strings of the filter (`ui.status.*`). */
const STATES = ["in_progress", "complete", "no_object"];

const KINDS = {
  all: "ui.data.filter.all",
  unlabeled: "ui.data.filter.unlabeled",
  labeled: "ui.data.filter.labeled",
};

/**
 * Create the chips.
 * @param {Object} options - how they work.
 * @param {string} options.projectId - the project (for the recent classes in the picker).
 * @param {string} [options.type] - the annotation type whose labels the filter is about.
 * @param {Array<{id: string, name: string, color: string}>} options.classes - the classes of the project.
 * @param {boolean} [options.reference=false] - add the "Reference" segment (the Data grid has it; the Label queue never
 *   does, so the person labels blind).
 * @param {boolean} [options.states=false] - a type of boxes: the "Show" select also has In progress, Complete and No object.
 * @param {boolean} [options.compact=false] - one "Show" select instead of the segmented controls (a narrow panel).
 * @param {boolean} [options.kinds=true] - draw the kinds (All, Unlabeled, Labeled); false when the review filter
 *   (`review-filter.js`) gives the segments and this bar only adds "By class".
 * @param {boolean} [options.levels=false] - add the chips "Suggested: Likely / Uncertain / Don't know" (the images nobody
 *   labeled whose suggestion has that level); they only make sense once a model has learned (see `setLevels`).
 * @param {HTMLElement|null} [options.after=null] - drawn after "By class" (the tag filter of the Label queue).
 * @param {Function} options.onChange - called with the new filter `{kind, classIds, level?}` when the person picks one.
 * @returns {Object} the bar: `element`, `set(filter)`, `announce(count)`, `setClasses(classes)`,
 *   `setReferenceCount(count)`, `setLevels(on)` and `refresh()` (texts again).
 */
export function createFilterBar({ projectId, type = CLASSIFICATION, classes, reference = false, levels = false, states = false, compact = false, kinds = true, after = null, onChange }) {
  // referenceCount: how many images are kept to measure (null while unknown): the chip carries it and is not drawn at zero
  const s = { reference, levels, states, compact, withKinds: kinds, after, onChange, filter: ALL, referenceCount: null };
  s.element = el("div", { class: "chips filter-bar", role: "group" });
  s.classFilter = createClassFilter({ projectId, type, classes, onChange: (ids) => change(s, withClassIds(s.filter, ids)) });
  paint(s);
  return {
    element: s.element,
    set: (next) => show(s, next),
    announce: (count) => s.classFilter.announce(count),
    setClasses: (next) => setClasses(s, next),
    setReferenceCount: (count) => setReferenceCount(s, count),
    setLevels: (on) => setLevels(s, on),
    refresh: () => paint(s),
  };
}

/**
 * Apply a filter chosen by the person.
 * @param {Object} s - the state of the bar.
 * @param {{kind: string, classIds: string[]}} next - the filter.
 */
function change(s, next) {
  s.filter = next;
  paint(s);
  s.onChange(next);
}

/**
 * Show a filter without calling `onChange`.
 * @param {Object} s - the state of the bar.
 * @param {{kind: string, classIds: string[]}} next - the filter.
 */
function show(s, next) {
  s.filter = next;
  paint(s);
}

/**
 * Give the bar other classes.
 * @param {Object} s - the state of the bar.
 * @param {Array<{id: string, name: string, color: string}>} next - the classes.
 */
function setClasses(s, next) {
  s.classFilter.setClasses(next);
  paint(s);
}

/**
 * Give the number of images kept to measure: the "Kept to measure" chip shows it and disappears at zero.
 * @param {Object} s - the state of the bar.
 * @param {number|null} count - the images kept to measure, or null while it is not known.
 */
function setReferenceCount(s, count) {
  if (count !== s.referenceCount) {
    s.referenceCount = count;
    paint(s);
  }
}

/**
 * Show or hide the chips of the suggestion levels (a filter on a level is cleared when they go away).
 * @param {Object} s - the state of the bar.
 * @param {boolean} on - true from the first model on.
 */
function setLevels(s, on) {
  if (on === s.levels) {
    return;
  }
  s.levels = on;
  if (!on && s.filter.kind === "level") {
    change(s, ALL);
    return;
  }
  paint(s);
}

/**
 * Build the "Show" select of a compact bar: every kind and every mark in one list.
 * @param {Object} s - the state of the bar.
 * @returns {HTMLElement} the select.
 */
function showSelect(s) {
  const { filter } = s;
  const choices = [...Object.entries(KINDS).map(([kind, key]) => [kind, t(key)]), ...(s.states ? STATES.map((value) => [`status-${value}`, t(`ui.status.${value}`)]) : [])];
  const select = el("select", { class: "input input-sm show-select", "aria-label": t("ui.data.filter.label") }, ...choices.map(([value, text]) => el("option", { value, text })));
  select.value = filter.kind === "status" ? `status-${filter.status?.[0]}` : filter.kind;
  if (!choices.some(([value]) => value === select.value)) {
    select.selectedIndex = -1;  // a class (or a level) is chosen: the chip says which
  }
  select.addEventListener("change", () => pickShown(s, select.value));
  return select;
}

/**
 * Apply a choice of the "Show" select.
 * @param {Object} s - the state of the bar.
 * @param {string} value - a kind, or `status-<state>`.
 */
function pickShown(s, value) {
  const [kind, state] = value.split("-");
  const classIds = s.filter.classIds ?? [];
  change(s, kind === "status" ? { kind, classIds, status: [state] } : withClassIds({ kind: value }, classIds));
}

/**
 * Build the buttons of the kinds, with "Reference" when the bar has it and it is not empty.
 * @param {Object} s - the state of the bar.
 * @returns {HTMLElement[]} the buttons.
 */
function kindButtons(s) {
  const { filter } = s;
  const kinds = Object.entries(KINDS).map(([kind, key]) =>
    el("button", {
      type: "button",
      "data-filter": kind,
      "aria-pressed": String(filter.kind === kind),
      text: t(key),
      onclick: () => change(s, withClassIds({ kind }, filter.classIds ?? [])),
    }),
  );
  if (s.reference && (s.referenceCount !== 0 || filter.kind === "reference")) {
    const word = t("ui.data.filter.reference");
    kinds.push(
      el("button", {
        type: "button",
        class: "chip-reference",
        "data-filter": "reference",
        "aria-pressed": String(filter.kind === "reference"),
        text: s.referenceCount === null ? word : t("ui.data.filter.reference_count", { name: word, count: formatNumber(s.referenceCount) }),
        onclick: () => change(s, { kind: "reference", classIds: [] }),
      }),
    );
  }
  return kinds;
}

/**
 * Build the chips of the suggestion levels, with their caption.
 * @param {Object} s - the state of the bar.
 * @returns {HTMLElement[]} the caption and the chips, or nothing before the first model.
 */
function levelChips(s) {
  if (!s.levels) {
    return [];
  }
  const { filter } = s;
  const chips = LEVELS.map((level) =>
    el(
      "button",
      {
        type: "button",
        class: `chip-level is-${level}`,
        "data-filter": `level-${level}`,
        "aria-pressed": String(filter.kind === "level" && filter.level === level),
        onclick: () => change(s, { kind: "level", classIds: filter.classIds ?? [], level }),
      },
      el("span", { class: "suggest-icon", "aria-hidden": "true" }, icon(LEVEL_ICONS[level])),
      el("span", { text: levelText(level) }),
    ),
  );
  return [el("span", { class: "chip-group-label muted", text: t("ui.learn.filter.suggested") }), el("div", { class: "segmented segmented-levels" }, ...chips)];
}

/**
 * Draw the chips for the current filter.
 * @param {Object} s - the state of the bar.
 */
function paint(s) {
  s.element.setAttribute("aria-label", t("ui.data.filter.label"));
  const kinds = kindButtons(s);
  const chips = s.compact ? showSelect(s) : el("div", { class: "segmented" }, ...kinds);
  const shown = s.withKinds ? [chips] : kinds.filter((button) => button.dataset.filter === "reference");  // the segments are elsewhere
  s.classFilter.set(s.filter.classIds ?? []);
  s.element.replaceChildren(...shown, s.classFilter.element, ...(s.after ? [s.after] : []), ...levelChips(s));
}
