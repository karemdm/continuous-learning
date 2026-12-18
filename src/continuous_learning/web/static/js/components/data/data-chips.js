/**
 * The filters in use on the Data page, as a row of chips beside the Filters button: one chip per filter (the task or
 * job, each class, the images kept to measure, each tag, each flag or check and, on a phone, the segment), each with
 * an "x" that takes that filter away, as the applied filters of a commercial image library.
 * @module components/data/data-chips
 */

import { el } from "../../shell/dom.js";
import { t } from "../../shell/i18n.js";
import { icon } from "../../shell/icons.js";
import { ALL, withClassIds, statusSegment } from "../../shell/image-filter.js";
import { WHOLE } from "../scope-bar.js";
import { CHIPS, chipPressed, setMarks, toggleChip } from "./data-flags.js";
import { applyReview, showFilter } from "./data-review.js";
import { showScope } from "./data-scope.js";
import { FILTER_SEGMENTS, PHONE } from "./data-state.js";
import { setTags } from "./data-tags.js";

/**
 * Name the task or job the grid shows: the task, then the job as its select writes it.
 * @param {Object} s - the state of the page.
 * @returns {string} for example "Task 1" or "Task 1 · Job 2 (1 to 50)".
 */
function scopeText(s) {
  const task = s.tasks.find((item) => item.id === s.scope.task)?.name ?? String(s.scope.task);
  const job = s.scope.job === null ? null : s.scopeBar.element.querySelector("#scope-job")?.selectedOptions[0]?.textContent;
  return job ? `${task} · ${job}` : task;
}

/**
 * The chips of the segment (a phone only: a wider screen shows the segments), the task and the classes.
 * @param {Object} s - the state of the page.
 * @returns {Array<{text: string, remove: Function}>} the chips.
 */
function viewChips(s) {
  const found = [];
  const { filter } = s;
  if (FILTER_SEGMENTS.has(filter.kind) && window.matchMedia(PHONE).matches) {
    const segment = filter.kind === "status" ? statusSegment(filter) : filter.kind;
    found.push({ text: t(`ui.review.segment.${segment}`), remove: () => withoutSegment(s) });
  }
  if (s.scope.task !== null) {
    found.push({ text: scopeText(s), remove: () => showScope(s, WHOLE, false) });
  }
  for (const id of filter.classIds ?? []) {
    const name = s.classes.find((item) => item.id === id)?.name ?? id;
    found.push({ text: name, remove: () => withoutClass(s, id) });
  }
  if (filter.kind === "reference") {
    found.push({ text: t("ui.data.filter.reference"), remove: () => withoutReference(s) });
  }
  return found;
}

/**
 * The chips of the tags and of the flags and checks.
 * @param {Object} s - the state of the page.
 * @returns {Array<{text: string, remove: Function}>} the chips.
 */
function markChips(s) {
  const found = s.tags.names.map((name) => ({ text: name, remove: () => withoutTag(s, name) }));
  for (const chip of CHIPS.filter((item) => chipPressed(s, item))) {
    found.push({ text: t(chip.text), remove: () => toggleChip(s, chip) });
  }
  if (s.marks.issues) {
    found.push({ text: t("ui.checks.chip"), remove: () => setMarks(s, { ...s.marks, issues: false }) });
  }
  return found;
}

/**
 * Take the segment away (the segments are in the panel of the filters on a phone).
 * @param {Object} s - the state of the page.
 */
function withoutSegment(s) {
  s.reviewFilter.set({ segment: null, level: null });
  applyReview(s, s.reviewFilter.state());
}

/**
 * Take one class out of the filter.
 * @param {Object} s - the state of the page.
 * @param {string} id - the class.
 */
function withoutClass(s, id) {
  s.filter = withClassIds(s.filter, (s.filter.classIds ?? []).filter((item) => item !== id));
  showFilter(s);
}

/**
 * Take the "Kept to measure" filter away; the classes stay.
 * @param {Object} s - the state of the page.
 */
function withoutReference(s) {
  s.filter = withClassIds(ALL, s.filter.classIds ?? []);
  showFilter(s);
}

/**
 * Take one tag out of the filter.
 * @param {Object} s - the state of the page.
 * @param {string} name - the tag.
 */
function withoutTag(s, name) {
  const chosen = { names: s.tags.names.filter((item) => item !== name), mode: s.tags.mode };
  s.tagFilter?.set(chosen);
  setTags(s, chosen);
}

/**
 * Every filter in use, in the order of the panel.
 * @param {Object} s - the state of the page.
 * @returns {Array<{text: string, remove: Function}>} one chip per filter.
 */
export function activeFilters(s) {
  return [...viewChips(s), ...markChips(s)];
}

/**
 * Draw one chip with its "x"; the "x" takes the filter away and the focus goes to the Filters button.
 * @param {Object} s - the state of the page.
 * @param {{text: string, remove: Function}} chip - the chip.
 * @returns {HTMLElement} the item of the list.
 */
function chipElement(s, chip) {
  const label = t("ui.filter.remove_class", { name: chip.text });
  const remove = el("button", { type: "button", class: "class-chip-remove", "aria-label": label, title: label }, icon("close"));
  remove.addEventListener("click", () => {
    s.q("#filters-toggle").focus();
    chip.remove();
  });
  return el("li", { class: "class-chip-item" }, el("span", { class: "class-chip-text", text: chip.text }), remove);
}

/**
 * Write the chips of the filters in use (none: the row is hidden).
 * @param {Object} s - the state of the page.
 */
export function paintActiveFilters(s) {
  const list = s.q("#filters-chips");
  if (!list) {
    return;
  }
  const chips = activeFilters(s);
  list.replaceChildren(...chips.map((chip) => chipElement(s, chip)));
  list.hidden = chips.length === 0;
  list.setAttribute("aria-label", t("ui.data.filters_active", { count: chips.length }));
}
