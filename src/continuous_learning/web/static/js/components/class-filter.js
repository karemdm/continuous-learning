/**
 * The class filter of Data and Label: the button "+ Class" (opens the picker with checkboxes), one chip per class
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
import { typePath } from "../shell/types.js";
import { classSwatch } from "./class-chip.js";
import { openClassMultiDialog } from "./class-multi-dialog.js";

/** The most chips drawn before "+N" (two on a phone). */
export const MAX_CHIPS = 8;
export const MAX_CHIPS_PHONE = 2;
/** The characters of a class name shown in a chip; the full name is in its tooltip and its label. */
export const NAME_CHARS = 18;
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
export function createClassFilter({ projectId, type, classes: initial, onChange }) {
  let classes = initial;
  let ids = [];
  const add = el("button", { type: "button", class: "btn btn-secondary btn-sm class-add", "data-class-add": "" });
  const chips = el("ul", { class: "class-chips" });
  const tail = el("div", { class: "class-tail" });
  const live = el("p", { class: "sr-only", role: "status", "aria-live": "polite" });
  const element = el("div", { class: "class-filter" }, add, chips, tail, live);

  /**
   * Read the number of images of each class.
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
   * Keep these classes (in the order of the project) and tell the page.
   * @param {string[]} next - the class ids.
   */
  function change(next) {
    ids = classes.map((item) => item.id).filter((id) => next.includes(id));
    paint();
    onChange([...ids]);
  }

  /**
   * Open the picker with the classes of the filter ticked; "Show N classes" applies them and the focus goes back
   * to "+ Class".
   */
  async function choose() {
    const counts = await readCounts();
    openClassMultiDialog({ classes, counts, selected: ids, onApply: change });
  }

  /**
   * Move the focus among the "x" buttons of the chips.
   * @param {number} index - the chip to move from.
   * @param {number} step - -1 for the previous chip, 1 for the next one.
   */
  function moveFocus(index, step) {
    const buttons = [...chips.querySelectorAll(".class-chip-remove")];
    buttons[Math.min(Math.max(index + step, 0), buttons.length - 1)]?.focus();
  }

  /**
   * Remove one class and place the focus on the next chip, else on "+ Class".
   * @param {string} id - the class id.
   * @param {number} index - the place of its chip.
   */
  function remove(id, index) {
    change(ids.filter((item) => item !== id));
    const buttons = [...chips.querySelectorAll(".class-chip-remove")];
    (buttons[Math.min(index, buttons.length - 1)] ?? add).focus();
  }

  /**
   * Remove every class; the focus goes to "+ Class".
   */
  function clear() {
    change([]);
    add.focus();
  }

  /**
   * Build the chip of a class.
   * @param {{id: string, name: string, color: string}} item - the class.
   * @param {number} index - its place among the chips.
   * @returns {HTMLElement} the list item.
   */
  function chip(item, index) {
    const label = t("ui.filter.remove_class", { name: item.name });
    const button = el("button", { type: "button", class: "class-chip-remove", "aria-label": label, title: label, text: "×", "data-class": item.id });
    button.addEventListener("click", () => remove(item.id, index));
    button.addEventListener("keydown", (event) => {
      if (event.key === "ArrowLeft" || event.key === "ArrowRight") {
        event.preventDefault();
        moveFocus(index, event.key === "ArrowLeft" ? -1 : 1);
      } else if (event.key === "Delete" || event.key === "Backspace") {
        event.preventDefault();
        remove(item.id, index);
      }
    });
    return el("li", { class: "class-chip-item", style: `--c: ${item.color}`, title: item.name, "data-class": item.id }, classSwatch(item), el("span", { class: "class-chip-text", text: shortName(item.name) }), button);
  }

  /**
   * Draw the button, the chips, "+N" and "Clear".
   */
  function paint() {
    element.dataset.mounted = element.isConnected ? "yes" : "no";
    const limit = window.matchMedia(PHONE).matches ? MAX_CHIPS_PHONE : MAX_CHIPS;
    const items = ids.map((id) => classes.find((item) => item.id === id)).filter(Boolean);
    add.textContent = t("ui.filter.add_class");
    chips.setAttribute("aria-label", t("ui.filter.class_title"));
    const rest = [];
    if (items.length > limit) {
      const label = t("ui.filter.more_classes", { count: items.length - limit });
      rest.push(el("button", { type: "button", class: "btn btn-ghost btn-sm class-more", text: `+${items.length - limit}`, title: label, "aria-label": label, onclick: choose }));
    }
    if (items.length > 0) {
      rest.push(el("button", { type: "button", class: "btn btn-ghost btn-sm class-clear", text: t("ui.filter.clear"), onclick: clear }));
    }
    chips.replaceChildren(...items.slice(0, limit).map(chip));
    tail.replaceChildren(...rest);
  }

  add.addEventListener("click", choose);
  const phone = window.matchMedia(PHONE);
  /**
   * Draw again when the screen crosses the phone width (two chips or eight); stop listening once the bar has left
   * the page.
   */
  function resized() {
    if (element.isConnected) {
      paint();
    } else if (element.dataset.mounted === "yes") {
      phone.removeEventListener("change", resized);
    }
  }
  phone.addEventListener("change", resized);
  paint();
  return {
    element,
    /**
     * Show these classes without calling `onChange`.
     * @param {string[]} next - the class ids (the ones the project does not have are dropped).
     */
    set(next) {
      ids = classes.map((item) => item.id).filter((id) => next.includes(id));
      paint();
    },
    /**
     * Give the classes in the filter.
     * @returns {string[]} the class ids, in the order of the classes of the project.
     */
    ids: () => [...ids],
    /**
     * Give the filter the classes of the project (a class may have been added, renamed or removed).
     * @param {Array<{id: string, name: string, color: string}>} next - the classes.
     */
    setClasses(next) {
      classes = next;
      ids = ids.filter((id) => classes.some((item) => item.id === id));
      paint();
    },
    /**
     * Say what the list shows, politely, for a screen reader.
     * @param {number} count - the images in the list now.
     */
    announce(count) {
      const names = ids.map((id) => classes.find((item) => item.id === id)?.name).filter(Boolean).join(", ");
      live.textContent = names === "" ? "" : t("ui.filter.live", { names, count });
    },
    refresh: paint,
  };
}
