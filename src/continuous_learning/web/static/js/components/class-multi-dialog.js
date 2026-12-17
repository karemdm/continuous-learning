/**
 * A dialog that asks for one or more classes, for the class filter of Data and Label: a search box on top, one
 * row per class (checkbox, swatch, name, image count) and a footer with "Show N classes" and "Cancel". Enter in
 * the search box toggles the first match, Space toggles the focused row, Esc closes (the dialog gives the focus
 * back to the button that opened it).
 * @module components/class-multi-dialog
 */

import { openDialog } from "../shell/dialog.js";
import { el } from "../shell/dom.js";
import { formatNumber } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { searchByName } from "../shell/search.js";
import { CLASS_FILTER_MAX } from "../shell/image-filter.js";
import { classSwatch } from "./class-chip.js";

/**
 * Draw the button that applies the choice: its count, and disabled with none.
 * @param {{chosen: Set<string>, apply: HTMLButtonElement}} s - the state of the dialog.
 */
function paintApply(s) {
  s.apply.textContent = t("ui.filter.show_classes", { count: s.chosen.size });
  s.apply.disabled = s.chosen.size === 0;
}

/**
 * Toggle one class (at most `CLASS_FILTER_MAX` can be chosen).
 * @param {{chosen: Set<string>, apply: HTMLButtonElement}} s - the state of the dialog.
 * @param {string} id - the class id.
 * @param {HTMLInputElement} box - its checkbox, which follows the result.
 */
function toggleClass(s, id, box) {
  if (s.chosen.has(id)) {
    s.chosen.delete(id);
  } else if (s.chosen.size < CLASS_FILTER_MAX) {
    s.chosen.add(id);
  }
  box.checked = s.chosen.has(id);
  paintApply(s);
}

/**
 * Build the row of a class.
 * @param {Object} s - the state of the dialog.
 * @param {{id: string, name: string, color: string}} item - the class.
 * @returns {HTMLElement} the list item.
 */
function classRow(s, item) {
  const count = s.counts[item.id] ?? 0;
  const box = el("input", { type: "checkbox", "data-class": item.id, checked: s.chosen.has(item.id), "aria-label": `${item.name}, ${t("ui.picker.images", { count })}` });
  box.addEventListener("change", () => toggleClass(s, item.id, box));
  // the click on the checkbox itself already toggled it: `toggleClass` only keeps the set and the box in step
  box.addEventListener("click", (event) => event.stopPropagation());
  return el(
    "li",
    {},
    el("label", { class: "class-multi-row", title: item.name }, box, classSwatch(item), el("span", { class: "picker-name", text: item.name }), el("span", { class: "picker-count", "aria-hidden": "true", text: formatNumber(count) })),
  );
}

/**
 * Draw the rows that match the text typed.
 * @param {Object} s - the state of the dialog.
 */
function renderRows(s) {
  const shown = searchByName(s.classes, s.query);
  s.list.replaceChildren(...shown.map((item) => classRow(s, item)));
  s.empty.hidden = shown.length > 0;
}

/**
 * Apply the choice and close.
 * @param {Object} s - the state of the dialog.
 */
function applyChoice(s) {
  if (s.chosen.size === 0) {
    return;
  }
  const ids = s.classes.map((item) => item.id).filter((id) => s.chosen.has(id));
  s.handle.close();
  s.onApply(ids);
}

/**
 * Ask the person for the classes to show.
 * @param {Object} options - what to show.
 * @param {Array<{id: string, name: string, color: string}>} options.classes - the classes in project order.
 * @param {Object<string, number>} [options.counts] - images per class id.
 * @param {string[]} [options.selected] - the class ids already in the filter.
 * @param {Function} options.onApply - called with the chosen ids (in the order of the classes) after the dialog
 *   closed, only when the person pressed "Show N classes".
 * @returns {{element: HTMLDialogElement, close: Function}} the dialog.
 */
export function openClassMultiDialog({ classes, counts = {}, selected = [], onApply }) {
  const search = el("input", { type: "search", class: "input picker-input", autocomplete: "off", spellcheck: "false", "aria-label": t("ui.picker.search"), placeholder: t("ui.picker.search") });
  const list = el("ul", { class: "class-multi-list" });
  const empty = el("p", { class: "muted", hidden: true, text: t("ui.filter.no_class_match") });
  const apply = el("button", { type: "button", class: "btn btn-primary" });
  const cancel = el("button", { type: "button", class: "btn btn-secondary", text: t("ui.filter.cancel"), onclick: () => s.handle.close() });
  const body = el(
    "div",
    { class: "class-dialog class-multi" },
    el("p", { class: "muted", text: t("ui.filter.class_body") }),
    search,
    list,
    empty,
    el("div", { class: "class-multi-foot" }, cancel, apply),
  );
  const s = { chosen: new Set(selected), handle: null, query: "", classes, counts, apply, list, empty, onApply };

  search.addEventListener("input", () => {
    s.query = search.value;
    renderRows(s);
  });
  search.addEventListener("keydown", (event) => {
    if (event.key === "Enter") {
      event.preventDefault();
      const first = list.querySelector("input[type=checkbox]");
      if (first) {
        first.click();
      }
    }
  });
  apply.addEventListener("click", () => applyChoice(s));
  paintApply(s);
  renderRows(s);
  s.handle = openDialog({ title: t("ui.filter.class_title"), body, closeButton: false, initialFocus: ".picker-input" });
  return s.handle;
}
