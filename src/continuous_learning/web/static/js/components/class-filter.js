/**
 * The class filter of Data and Label: the chip "+ Class" (opens the picker with checkboxes), one chip per class
 * in the filter (swatch, name, and an "x" that removes it) and "Clear". The classes are shown inside the segment
 * that is selected (the page composes them with it). The bar draws up to `MAX_CHIPS` chips and then "+N", which
 * opens the picker; on a narrow screen it draws two. A polite live region says what is shown.
 *
 * Keyboard: each "x" is a tab stop, Left and Right move between the chips, Delete or Backspace on a chip removes it
 * and moves the focus to the next chip (else to "+ Class"), and after "Clear" the focus goes to "+ Class".
 * @module components/class-filter
 */

import { api } from "../shell/api.js";
import { el } from "../shell/dom.js";
import { t } from "../shell/i18n.js";
import { icon } from "../shell/icons.js";
import { typePath } from "../shell/types.js";
import { classSwatch } from "./class-chip.js";
import { openClassMultiDialog } from "./class-multi-dialog.js";

/** The most chips drawn before "+N" (two on a phone). */
export const MAX_CHIPS = 8;
const MAX_CHIPS_PHONE = 2;
/** The characters of a class name shown in a chip; the full name is in its tooltip and its label. */
const NAME_CHARS = 18;
const PHONE = "(max-width: 767px)";

/**
 * Cut a class name for a chip.
 * @param {string} name - the full name.
 * @returns {string} the name, with an ellipsis when it is longer than `NAME_CHARS`.
 */
export function shortName(name) {
  const letters = [...name];
  return letters.length > NAME_CHARS ? `${letters.slice(0, NAME_CHARS).join("")}…` : name;
}

/**
 * Create the class filter.
 * @param {Object} options - how it works.
 * @param {string} options.projectId - the project.
 * @param {string} options.type - the annotation type whose per-class counts the picker shows.
 * @param {Array<{id: string, name: string, color: string}>} options.classes - the classes of the project.
 * @param {Function} options.onChange - called with the new list of class ids (in the order of the classes) when the
 *   person adds, removes or clears.
 * @returns {Object} the filter: `element`, `set(ids)`, `ids()`, `setClasses(classes)`, `announce(count)` and
 *   `refresh()` (texts again).
 */
export function createClassFilter({ projectId, type, classes, onChange }) {
  const s = { projectId, type, classes, onChange, ids: [], phone: window.matchMedia(PHONE) };
  // a chip like Tags beside it: the same size, the same small icon
  s.addLabel = el("span");
  const add = { type: "button", class: "chip class-add", "data-class-add": "" };
  s.add = el("button", add, icon("plus"), s.addLabel);
  s.chips = el("ul", { class: "class-chips" });
  s.tail = el("div", { class: "class-tail" });
  s.live = el("p", { class: "sr-only", role: "status", "aria-live": "polite" });
  s.element = el("div", { class: "class-filter" }, s.add, s.chips, s.tail, s.live);
  s.add.addEventListener("click", () => choose(s));
  s.resized = () => resized(s);
  s.phone.addEventListener("change", s.resized);
  paint(s);
  return {
    element: s.element,
    set: (next) => show(s, next),
    ids: () => [...s.ids],
    setClasses: (next) => setClasses(s, next),
    announce: (count) => announce(s, count),
    refresh: () => paint(s),
  };
}

/**
 * Read the number of images of each class.
 * @param {Object} s - the state of the filter.
 * @returns {Promise<Object<string, number>>} images per class id; empty when they could not be read.
 */
async function readCounts(s) {
  try {
    return (await api(`${typePath(s.projectId, s.type)}/labels/summary`, { quiet: true })).per_class;
  } catch (error) {
    return {};  // the classes show without counts
  }
}

/**
 * Keep these classes, in the order of the project (the ones the project does not have are dropped).
 * @param {Object} s - the state of the filter.
 * @param {string[]} next - the class ids.
 */
function keep(s, next) {
  s.ids = s.classes.map((item) => item.id).filter((id) => next.includes(id));
}

/**
 * Keep these classes and tell the page.
 * @param {Object} s - the state of the filter.
 * @param {string[]} next - the class ids.
 */
function change(s, next) {
  keep(s, next);
  paint(s);
  s.onChange([...s.ids]);
}

/**
 * Show these classes without calling `onChange`.
 * @param {Object} s - the state of the filter.
 * @param {string[]} next - the class ids.
 */
function show(s, next) {
  keep(s, next);
  paint(s);
}

/**
 * Give the filter the classes of the project (a class may have been added, renamed or removed).
 * @param {Object} s - the state of the filter.
 * @param {Array<{id: string, name: string, color: string}>} next - the classes.
 */
function setClasses(s, next) {
  s.classes = next;
  s.ids = s.ids.filter((id) => next.some((item) => item.id === id));
  paint(s);
}

/**
 * Say what the list shows, politely, for a screen reader.
 * @param {Object} s - the state of the filter.
 * @param {number} count - the images in the list now.
 */
function announce(s, count) {
  const names = s.ids.map((id) => s.classes.find((item) => item.id === id)?.name).filter(Boolean).join(", ");
  s.live.textContent = names === "" ? "" : t("ui.filter.live", { names, count });
}

/**
 * Open the picker with the classes of the filter ticked; "Show N classes" applies them and the focus goes back to
 * "+ Class".
 * @param {Object} s - the state of the filter.
 * @returns {Promise<void>} resolves when the picker is open.
 */
async function choose(s) {
  const counts = await readCounts(s);
  openClassMultiDialog({ classes: s.classes, counts, selected: s.ids, onApply: (next) => change(s, next) });
}

/**
 * Move the focus among the "x" buttons of the chips.
 * @param {Object} s - the state of the filter.
 * @param {number} index - the chip to move from.
 * @param {number} step - -1 for the previous chip, 1 for the next one.
 */
function moveFocus(s, index, step) {
  const buttons = [...s.chips.querySelectorAll(".class-chip-remove")];
  buttons[Math.min(Math.max(index + step, 0), buttons.length - 1)]?.focus();
}

/**
 * Remove one class and place the focus on the next chip, else on "+ Class".
 * @param {Object} s - the state of the filter.
 * @param {string} id - the class id.
 * @param {number} index - the place of its chip.
 */
function remove(s, id, index) {
  change(s, s.ids.filter((item) => item !== id));
  const buttons = [...s.chips.querySelectorAll(".class-chip-remove")];
  (buttons[Math.min(index, buttons.length - 1)] ?? s.add).focus();
}

/**
 * Remove every class; the focus goes to "+ Class".
 * @param {Object} s - the state of the filter.
 */
function clear(s) {
  change(s, []);
  s.add.focus();
}

/**
 * Answer the keys on the "x" of a chip: the arrows move between the chips, Delete or Backspace removes it.
 * @param {Object} s - the state of the filter.
 * @param {KeyboardEvent} event - the key.
 * @param {string} id - the class of the chip.
 * @param {number} index - the place of the chip.
 */
function onChipKey(s, event, id, index) {
  if (event.key === "ArrowLeft" || event.key === "ArrowRight") {
    event.preventDefault();
    moveFocus(s, index, event.key === "ArrowLeft" ? -1 : 1);
  } else if (event.key === "Delete" || event.key === "Backspace") {
    event.preventDefault();
    remove(s, id, index);
  }
}

/**
 * Build the chip of a class.
 * @param {Object} s - the state of the filter.
 * @param {{id: string, name: string, color: string}} item - the class.
 * @param {number} index - its place among the chips.
 * @returns {HTMLElement} the list item.
 */
function chip(s, item, index) {
  const label = t("ui.filter.remove_class", { name: item.name });
  const button = el("button", { type: "button", class: "class-chip-remove", "aria-label": label, title: label, "data-class": item.id }, icon("close"));
  button.addEventListener("click", () => remove(s, item.id, index));
  button.addEventListener("keydown", (event) => onChipKey(s, event, item.id, index));
  return el("li", { class: "class-chip-item", style: `--c: ${item.color}`, title: item.name, "data-class": item.id }, classSwatch(item), el("span", { class: "class-chip-text", text: shortName(item.name) }), button);
}

/**
 * Draw the button (hidden while the type has no class), the chips, "+N" and "Clear" (from two classes on).
 * @param {Object} s - the state of the filter.
 */
function paint(s) {
  s.element.dataset.mounted = s.element.isConnected ? "yes" : "no";
  const limit = s.phone.matches ? MAX_CHIPS_PHONE : MAX_CHIPS;
  const items = s.ids.map((id) => s.classes.find((item) => item.id === id)).filter(Boolean);
  s.addLabel.textContent = t("ui.filter.add_class");
  s.add.hidden = s.classes.length === 0;  // a type with no class yet has nothing to choose
  s.chips.setAttribute("aria-label", t("ui.filter.class_title"));
  const rest = [];
  if (items.length > limit) {
    const label = t("ui.filter.more_classes", { count: items.length - limit });
    rest.push(el("button", { type: "button", class: "btn btn-ghost btn-sm class-more", text: `+${items.length - limit}`, title: label, "aria-label": label, onclick: () => choose(s) }));
  }
  if (items.length > 1) {  // one chip is cleared by its own x
    rest.push(el("button", { type: "button", class: "btn btn-ghost btn-sm class-clear", text: t("ui.filter.clear"), onclick: () => clear(s) }));
  }
  s.chips.replaceChildren(...items.slice(0, limit).map((item, index) => chip(s, item, index)));
  s.tail.replaceChildren(...rest);
}

/**
 * Draw again when the screen crosses the phone width (two chips or eight); stop listening once the bar has left the
 * page.
 * @param {Object} s - the state of the filter.
 */
function resized(s) {
  if (s.element.isConnected) {
    paint(s);
  } else if (s.element.dataset.mounted === "yes") {
    s.phone.removeEventListener("change", s.resized);
  }
}
