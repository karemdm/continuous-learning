/**
 * The pager of a long list of records read a page at a time: "101–200 of 1,500" with Previous and Next (and, for a
 * list of many pages, First and Last), off at the ends, hidden while the whole list fits on one page.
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
 * @param {Function} [options.onEnd] - called with "first" (First) or "last" (Last); without it the pager has no
 *   First and Last.
 * @returns {{element: HTMLElement, paint: Function}} the pager; `paint(first, shown, total)` writes the range (the
 *   position of the first row shown, from 0, the rows shown and the rows in all) and turns the buttons on or off.
 */
export function createPager({ labelKey, onStep, onEnd = null }) {
  const range = el("span", { class: "muted", role: "status" });
  const previous = pagerButton(() => onStep(-1));
  const next = pagerButton(() => onStep(1));
  const start = onEnd ? pagerButton(() => onEnd("first")) : null;
  const end = onEnd ? pagerButton(() => onEnd("last")) : null;
  const buttons = el("span", { class: "pager-buttons" }, ...[start, previous, next, end].filter(Boolean));
  const element = el("nav", { class: "pager", hidden: true }, range, buttons);
  const parts = { element, range, previous, next, start, end, labelKey };
  return { element, paint: (first, shown, total) => paintPager(parts, first, shown, total) };
}

/**
 * Build a button of a pager (its text is written when it is painted, in the language of the screen).
 * @param {Function} onclick - what a click does.
 * @returns {HTMLButtonElement} the button.
 */
function pagerButton(onclick) {
  return el("button", { type: "button", class: "btn btn-secondary btn-sm", onclick });
}

/**
 * Write the range of a pager and turn its buttons on or off.
 * @param {{element: HTMLElement, range: HTMLElement, previous: HTMLButtonElement, next: HTMLButtonElement,
 *   start: ?HTMLButtonElement, end: ?HTMLButtonElement, labelKey: string}} parts - the pager's parts (First and
 *   Last are null when it has none) and the text key of its accessible name.
 * @param {number} first - the position of the first row shown, from 0.
 * @param {number} shown - the rows shown.
 * @param {number} total - the rows in all.
 * @returns {void}
 */
function paintPager({ element, range, previous, next, start, end, labelKey }, first, shown, total) {
  element.setAttribute("aria-label", t(labelKey));
  previous.textContent = t("ui.pager.previous");
  next.textContent = t("ui.pager.next");
  const numbers = { first: formatNumber(first + 1), last: formatNumber(first + shown), total: formatNumber(total) };
  range.textContent = shown > 0 ? t("ui.pager.range", numbers) : "";
  previous.disabled = first <= 0;
  next.disabled = first + shown >= total;
  if (start && end) {
    start.textContent = t("ui.pager.first");
    end.textContent = t("ui.pager.last");
    start.disabled = previous.disabled;
    end.disabled = next.disabled;
  }
  element.hidden = first <= 0 && first + shown >= total;
}
