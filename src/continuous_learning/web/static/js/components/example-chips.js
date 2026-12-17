/**
 * The examples per class of a run: a chip for each class with its swatch, name and count, the class with most
 * examples first, and "+N" with a popover for the classes past the first 12.
 * @module components/example-chips
 */

import { el } from "../shell/dom.js";
import { formatNumber } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { classSwatch } from "./class-chip.js";
import { createPopover } from "./popover.js";

const MAX_CHIPS = 12;  // more classes than this: the first 12 and "+N" with the rest in a popover

/**
 * Make one chip of a class: the swatch, the name and the count (muted).
 * @param {{id: string, name: string, color: string}} item - the class.
 * @param {number} count - its examples.
 * @returns {HTMLElement} the list item.
 */
function classChip(item, count) {
  return el("li", { class: "class-chip" }, classSwatch(item), el("span", { class: "class-chip-name", text: item.name }), el("span", { class: "muted", text: formatNumber(count) }));
}

/**
 * Make the "+N" of a long list: a button that opens a popover with the classes that did not fit (Esc closes it and
 * gives the focus back to the button).
 * @param {HTMLElement[]} rest - the chips that did not fit.
 * @returns {HTMLElement} the list item.
 */
function moreChips(rest) {
  const panelId = `chips-more-${Math.random().toString(36).slice(2, 8)}`;
  const label = t("ui.models.train.more_classes", { count: rest.length });
  const button = el("button", { type: "button", class: "chips-more-button", "aria-haspopup": "dialog", "aria-controls": panelId, "aria-label": label, text: `+${rest.length}` });
  const panel = el("div", { class: "chips-more-pop", id: panelId, role: "dialog", "aria-label": label, tabindex: "-1", hidden: true }, el("ul", { class: "class-chips" }, ...rest));
  const wrapper = el("li", { class: "chips-more" }, button, panel);
  createPopover({ wrapper, button, panel });
  button.addEventListener("click", () => {
    if (!panel.hidden) {
      panel.focus();
    }
  });
  return wrapper;
}

/**
 * Make the list of the examples per class, each with its swatch and name, the class with most examples first (equal
 * counts keep the order of the classes); past 12 classes it shows the first 12 and "+N".
 * @param {Array<{id: string, name: string, color: string}>} classes - the classes of the type.
 * @param {Object<string, number>} perClass - examples by class id.
 * @returns {HTMLElement} the list.
 */
export function examplesList(classes, perClass) {
  const counted = classes.filter((item) => (perClass[item.id] ?? 0) > 0);
  const items = counted.sort((a, b) => perClass[b.id] - perClass[a.id]).map((item) => classChip(item, perClass[item.id]));
  const shown = items.length > MAX_CHIPS ? [...items.slice(0, MAX_CHIPS), moreChips(items.slice(MAX_CHIPS))] : items;
  return el("ul", { class: "class-chips" }, ...shown);
}
