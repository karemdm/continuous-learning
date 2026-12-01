/**
 * The filters of an image list: one segmented control (All, Unlabeled, Labeled and, in Data, Reference), the button
 * "By class" and, once a model has learned, a segmented control for the suggestion levels. Choosing "By class" opens the class
 * picker; the chip then shows the class with its colour and a button to clear it. Used by the Data grid and the
 * Label queue, so both filter the same way. The two groups of a type of boxes (what is shown, and the status of the
 * boxes) are told apart by a divider and a caption, and filter together. In a narrow panel (`compact`, the Label
 * queue) the groups are one "Show" select with every choice, so the filters cost one row.
 * @module components/filter-bar
 */

import { api } from "../shell/api.js";
import { el } from "../shell/dom.js";
import { classSwatch } from "./class-chip.js";
import { t } from "../shell/i18n.js";
import { ALL } from "../shell/image-filter.js";
import { CLASSIFICATION, typePath } from "../shell/types.js";
import { openClassDialog } from "./class-dialog.js";
import { LEVELS, LEVEL_ICONS, levelText } from "./provenance-chip.js";
import { icon } from "../shell/icons.js";

/** The filters of a type of boxes: marked complete, with at least one box, neither (docs/models/README.md 2.4). */
export const MARKS = { complete: "ui.data.filter.complete", boxes: "ui.data.filter.boxes", empty: "ui.data.filter.empty" };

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
 * @param {boolean} [options.marks=false] - add the chips "Complete / With boxes / Empty" (a type of boxes).
 * @param {boolean} [options.compact=false] - one "Show" select instead of the segmented controls (a narrow panel).
 * @param {boolean} [options.kinds=true] - draw the kinds (All, Unlabeled, Labeled); false when the review filter
 *   (`review-filter.js`) gives the segments and this bar only adds "By class".
 * @param {boolean} [options.levels=false] - add the chips "Suggested: Likely / Uncertain / Don't know" (the images nobody
 *   labeled whose suggestion has that level); they only make sense once a model has learned (see `setLevels`).
 * @param {Function} options.onChange - called with the new filter `{kind, classId, level?}` when the person picks one.
 * @returns {Object} the bar: `element`, `set(filter)`, `setClasses(classes)`, `setLevels(on)` and `refresh()` (texts again).
 */
export function createFilterBar({ projectId, type = CLASSIFICATION, classes: initial, reference = false, levels: initialLevels = false, marks = false, compact = false, kinds: withKinds = true, onChange }) {
  let classes = initial;
  let levels = initialLevels;
  let filter = ALL;
  const element = el("div", { class: "chips filter-bar", role: "group" });

  /**
   * Read the number of images of each class (the same counts as the Label screen).
   * @returns {Promise<Object<string, number>>} images per class id; empty when they could not be read.
   */
  async function readCounts() {
    try {
      return (await api(`${typePath(projectId, type)}/labels/summary`, { quiet: true })).per_class;
    } catch (error) {
      return {};  // the classes show without counts
    }
  }

  /**
   * Open the picker to choose the class to show.
   */
  async function chooseClass() {
    const counts = await readCounts();
    openClassDialog({
      projectId,
      counts,
      title: t("ui.filter.class_title"),
      notes: [t("ui.filter.class_body")],
      classes,
      describe: (item) => t("ui.filter.show_class", { name: item.name }),
      onPick: (item) => change({ kind: "class", classId: item.id }),
    });
  }

  /**
   * Apply a filter chosen by the person.
   * @param {{kind: string, classId: string|null}} next - the filter.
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
    const choices = [...Object.entries(KINDS).map(([kind, key]) => [kind, t(key)]), ...(marks ? Object.entries(MARKS).map(([value, key]) => [`marks-${value}`, t(key)]) : [])];
    const select = el("select", { class: "input input-sm show-select", "aria-label": t("ui.data.filter.label") }, ...choices.map(([value, text]) => el("option", { value, text })));
    select.value = filter.kind === "marks" ? `marks-${filter.marks}` : filter.kind;
    if (!choices.some(([value]) => value === select.value)) {
      select.selectedIndex = -1;  // a class (or a level) is chosen: the chip says which
    }
    select.addEventListener("change", () => {
      const [kind, value] = select.value.split("-");
      change(kind === "marks" ? { kind, classId: null, marks: value } : { kind: select.value, classId: null });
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
        onclick: () => change({ kind, classId: null }),
      }),
    );
    if (reference) {
      kinds.push(
        el("button", {
          type: "button",
          class: "chip-reference",
          "data-filter": "reference",
          "aria-pressed": String(filter.kind === "reference"),
          text: t("ui.data.filter.reference"),
          onclick: () => change({ kind: "reference", classId: null }),
        }),
      );
    }
    const chips = compact ? showSelect() : el("div", { class: "segmented" }, ...kinds);
    const chosen = filter.kind === "class" ? classes.find((item) => item.id === filter.classId) : null;
    const byClass = el(
      "button",
      {
        type: "button",
        class: "btn btn-secondary btn-sm chip-class",
        "data-filter": "class",
        "aria-pressed": String(filter.kind === "class"),
        onclick: chooseClass,
      },
      chosen ? classSwatch(chosen) : null,
      el("span", { class: "chip-class-name", text: chosen ? t("ui.filter.class_chosen", { name: chosen.name }) : t("ui.data.filter.class") }),
    );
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
                  onclick: () => change({ kind: "level", classId: null, level }),
                },
                el("span", { class: "suggest-icon", "aria-hidden": "true" }, icon(LEVEL_ICONS[level])),
                el("span", { text: levelText(level) }),
              ),
            ),
          ),
        ]
      : [];
    const boxed = marks && !compact
      ? [
          el("span", { class: "chip-group-divider", "aria-hidden": "true" }),
          el("span", { class: "chip-group-label muted", text: t("ui.data.filter.status") }),
          el(
            "div",
            { class: "segmented segmented-marks" },
            ...Object.entries(MARKS).map(([value, key]) =>
              el("button", {
                type: "button",
                "data-filter": `marks-${value}`,
                "aria-pressed": String(filter.kind === "marks" && filter.marks === value),
                text: t(key),
                onclick: () => change({ kind: "marks", classId: null, marks: value }),
              }),
            ),
          ),
        ]
      : [];
    const shown = withKinds ? [chips] : kinds.filter((button) => button.dataset.filter === "reference");  // the segments are elsewhere
    element.replaceChildren(...shown, byClass, ...boxed, ...suggested);
    if (chosen) {
      element.append(el("button", { type: "button", class: "btn btn-ghost btn-sm", text: t("ui.filter.clear"), onclick: () => change(ALL) }));
    }
  }

  paint();
  return {
    element,
    /**
     * Show a filter without calling `onChange`.
     * @param {{kind: string, classId: string|null}} next - the filter.
     */
    set(next) {
      filter = next;
      paint();
    },
    /**
     * Give the bar other classes.
     * @param {Array<{id: string, name: string, color: string}>} next - the classes.
     */
    setClasses(next) {
      classes = next;
      paint();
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
