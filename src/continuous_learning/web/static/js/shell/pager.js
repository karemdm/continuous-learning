/**
 * The pager of a long list of records read a page at a time: "101–200 of 1,500" with Previous and Next, off at the
 * ends, hidden while the whole list fits on one page.
 * @module shell/pager
 */

import { el } from "./dom.js";
import { formatNumber } from "./format.js";
import { t } from "./i18n.js";

/**
 * Create a pager.
 * @param {Object} options - how it works.
 * @param {string} options.labelKey - the text key of its accessible name (which list it pages).
 * @param {Function} options.onStep - called with -1 (Previous) or 1 (Next).
 * @returns {{element: HTMLElement, paint: Function}} the pager; `paint(first, shown, total)` writes the range (the
 *   position of the first row shown, from 0, the rows shown and the rows in all) and turns the buttons on or off.
 */
export function createPager({ labelKey, onStep }) {
  const range = el("span", { class: "muted", role: "status" });
  const previous = el("button", { type: "button", class: "btn btn-secondary btn-sm", onclick: () => onStep(-1) });
  const next = el("button", { type: "button", class: "btn btn-secondary btn-sm", onclick: () => onStep(1) });
  const element = el("nav", { class: "pager", hidden: true }, range, el("span", { class: "pager-buttons" }, previous, next));
  const parts = { element, range, previous, next, labelKey };
  return { element, paint: (first, shown, total) => paintPager(parts, first, shown, total) };
}

/**
 * Write the range of a pager and turn its buttons on or off.
 * @param {{element: HTMLElement, range: HTMLElement, previous: HTMLButtonElement, next: HTMLButtonElement,
 *   labelKey: string}} parts - the pager's parts and the text key of its accessible name.
 * @param {number} first - the position of the first row shown, from 0.
 * @param {number} shown - the rows shown.
 * @param {number} total - the rows in all.
 * @returns {void}
 */
function paintPager({ element, range, previous, next, labelKey }, first, shown, total) {
  element.setAttribute("aria-label", t(labelKey));
  previous.textContent = t("ui.pager.previous");
  next.textContent = t("ui.pager.next");
  const numbers = { first: formatNumber(first + 1), last: formatNumber(first + shown), total: formatNumber(total) };
  range.textContent = shown > 0 ? t("ui.pager.range", numbers) : "";
  previous.disabled = first <= 0;
  next.disabled = first + shown >= total;
  element.hidden = first <= 0 && first + shown >= total;
}
