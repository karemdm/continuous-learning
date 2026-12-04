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
 * @param {Function} options.onChange - called with the new filter `{kind, classIds, level?}` when the person picks one.
 * @returns {Object} the bar: `element`, `set(filter)`, `setClasses(classes)`, `setReferenceCount(count)`, `setLevels(on)` and `refresh()` (texts again).
 */
export function createFilterBar({ projectId, type = CLASSIFICATION, classes: initial, reference = false, levels: initialLevels = false, states = false, compact = false, kinds: withKinds = true, onChange }) {
  let classes = initial;
  let levels = initialLevels;
  let filter = ALL;
  /** How many images are kept to measure (null while unknown): the chip carries it and is not drawn at zero. */
  let referenceCount = null;
  const element = el("div", { class: "chips filter-bar", role: "group" });

  const classFilter = createClassFilter({ projectId, type, classes, onChange: (ids) => change(withClassIds(filter, ids)) });

  /**
   * Apply a filter chosen by the person.
   * @param {{kind: string, classIds: string[]}} next - the filter.
   */
  function change(next) {
    filter = next;
    paint();
    onChange(next);
  }

  /**
   * Build the "Show" select of a compact bar: every kind and every mark in one list.
   * @returns {HTMLElement} the select.
   */
  function showSelect() {
    const choices = [...Object.entries(KINDS).map(([kind, key]) => [kind, t(key)]), ...(states ? STATES.map((value) => [`status-${value}`, t(`ui.status.${value}`)]) : [])];
    const select = el("select", { class: "input input-sm show-select", "aria-label": t("ui.data.filter.label") }, ...choices.map(([value, text]) => el("option", { value, text })));
    select.value = filter.kind === "status" ? `status-${filter.status?.[0]}` : filter.kind;
    if (!choices.some(([value]) => value === select.value)) {
      select.selectedIndex = -1;  // a class (or a level) is chosen: the chip says which
    }
    select.addEventListener("change", () => {
      const [kind, value] = select.value.split("-");
      change(kind === "status" ? { kind, classIds: filter.classIds ?? [], status: [value] } : withClassIds({ kind: select.value }, filter.classIds ?? []));
    });
    return select;
  }

  /**
   * Draw the chips for the current filter.
   */
  function paint() {
    element.setAttribute("aria-label", t("ui.data.filter.label"));
    const kinds = Object.entries(KINDS).map(([kind, key]) =>
      el("button", {
        type: "button",
        "data-filter": kind,
        "aria-pressed": String(filter.kind === kind),
        text: t(key),
        onclick: () => change(withClassIds({ kind }, filter.classIds ?? [])),
      }),
    );
    if (reference && (referenceCount !== 0 || filter.kind === "reference")) {
      const word = t("ui.data.filter.reference");
      kinds.push(
        el("button", {
          type: "button",
          class: "chip-reference",
          "data-filter": "reference",
          "aria-pressed": String(filter.kind === "reference"),
          text: referenceCount === null ? word : t("ui.data.filter.reference_count", { name: word, count: formatNumber(referenceCount) }),
          onclick: () => change({ kind: "reference", classIds: [] }),
        }),
      );
    }
    const chips = compact ? showSelect() : el("div", { class: "segmented" }, ...kinds);
    const suggested = levels
      ? [
          el("span", { class: "chip-group-label muted", text: t("ui.learn.filter.suggested") }),
          el(
            "div",
            { class: "segmented segmented-levels" },
            ...LEVELS.map((level) =>
              el(
                "button",
                {
                  type: "button",
                  class: `chip-level is-${level}`,
                  "data-filter": `level-${level}`,
                  "aria-pressed": String(filter.kind === "level" && filter.level === level),
                  onclick: () => change({ kind: "level", classIds: filter.classIds ?? [], level }),
                },
                el("span", { class: "suggest-icon", "aria-hidden": "true" }, icon(LEVEL_ICONS[level])),
                el("span", { text: levelText(level) }),
              ),
            ),
          ),
        ]
      : [];
    const shown = withKinds ? [chips] : kinds.filter((button) => button.dataset.filter === "reference");  // the segments are elsewhere
    classFilter.set(filter.classIds ?? []);
    element.replaceChildren(...shown, classFilter.element, ...suggested);
  }

  paint();
  return {
    element,
    /**
     * Show a filter without calling `onChange`.
     * @param {{kind: string, classIds: string[]}} next - the filter.
     */
    set(next) {
      filter = next;
      paint();
    },
    /**
     * Say what the list shows (the classes of the filter and how many images), for a screen reader.
     * @param {number} count - the images in the list now.
     */
    announce: (count) => classFilter.announce(count),
    /**
     * Give the bar other classes.
     * @param {Array<{id: string, name: string, color: string}>} next - the classes.
     */
    setClasses(next) {
      classes = next;
      classFilter.setClasses(next);
      paint();
    },
    /**
     * Give the number of images kept to measure: the "Kept to measure" chip shows it and disappears at zero.
     * @param {number|null} count - the images kept to measure, or null while it is not known.
     */
    setReferenceCount(count) {
      if (count !== referenceCount) {
        referenceCount = count;
        paint();
      }
    },
    /**
     * Show or hide the chips of the suggestion levels (a filter on a level is cleared when they go away).
     * @param {boolean} on - true from the first model on.
     */
    setLevels(on) {
      if (on === levels) {
        return;
      }
      levels = on;
      if (!on && filter.kind === "level") {
        change(ALL);
        return;
      }
      paint();
    },
    refresh: paint,
  };
}
