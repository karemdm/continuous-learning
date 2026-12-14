/**
 * The flags of a box or a polygon (Occluded, Truncated, Difficult): the names, how the editor reads and writes them
 * and the three check boxes the Shapes tab shows for the selected object. A flag only describes the object, it never
 * changes what a model learns. An object without flags is the common case: a flag that is off is not stored.
 * @module components/object-flags
 */

import { el } from "../shell/dom.js";

/** The flags, in the order they are shown. */
export const FLAG_NAMES = ["occluded", "truncated", "difficult"];

/**
 * Read the flags an object of the API has (a flag that is not there is off).
 * @param {Object} item - a stored box or polygon.
 * @returns {Object} `{occluded: true, ...}` with only the flags that are on.
 */
export function flagsRead(item) {
  return Object.fromEntries(FLAG_NAMES.filter((name) => item[name] === true).map((name) => [name, true]));
}

/**
 * Write the three flags of an object of the editor the way `PUT .../boxes` and `PUT .../shapes` take them: all three,
 * so that a flag turned off is sent as off.
 * @param {Object} item - a box or a polygon of the editor.
 * @returns {Object} `{occluded: boolean, truncated: boolean, difficult: boolean}`.
 */
export function flagBody(item) {
  return Object.fromEntries(FLAG_NAMES.map((name) => [name, item[name] === true]));
}

/**
 * Give an object a flag, or take it away (a flag that is off is not kept, so the object equals one read from the server).
 * @param {Object} item - a box or a polygon of the editor.
 * @param {string} name - the flag.
 * @param {boolean} on - true to set it.
 * @returns {Object} a copy of the object with the flag changed.
 */
export function withFlag(item, name, on) {
  const { [name]: _gone, ...rest } = item;
  return on ? { ...rest, [name]: true } : rest;
}

/**
 * Tell the flags that are on, in words.
 * @param {Object} item - a box or a polygon of the editor.
 * @param {Function} words - translates a text key.
 * @param {boolean} [short=false] - true for the one-letter marks of a row.
 * @returns {string} for example "Occluded, Difficult" (or "O D"); empty when none is on.
 */
export function flagsText(item, words, short = false) {
  const on = FLAG_NAMES.filter((name) => item[name] === true);
  return short ? on.map((name) => words(`ui.boxes.flags.mark_${name}`)).join(" ") : on.map((name) => words(`ui.boxes.flags.${name}`)).join(", ");
}

/**
 * Build the group of check boxes of the selected object.
 * @param {Object} options - how it works.
 * @param {Function} options.words - translates a text key.
 * @param {Function} options.onToggle - called with `(id, name, on)` when a box is ticked or cleared.
 * @returns {{element: HTMLElement, show: Function}} the group, and `show(item)` that fills it from the selected box or
 *   polygon (or hides it for none, or for a mask, which has no flags).
 */
export function createFlagBox({ words, onToggle }) {
  const inputs = new Map();
  let current = null;
  const legend = el("legend", { class: "flag-title" });
  const rows = FLAG_NAMES.map((name) => {
    const input = el("input", { type: "checkbox", name, "data-flag": name });
    input.addEventListener("change", () => current !== null && onToggle(current, name, input.checked));
    inputs.set(name, input);
    return el("label", { class: "check flag-check" }, input, el("span", { "data-word": name }));
  });
  const element = el("fieldset", { class: "flag-box", hidden: true }, legend, ...rows);
  return {
    element,
    show(item) {
      current = item && item.kind !== "mask" ? item.id : null;
      element.hidden = current === null;
      if (current === null) {
        return;
      }
      legend.textContent = words("ui.boxes.flags.title");
      for (const name of FLAG_NAMES) {
        inputs.get(name).checked = item[name] === true;
        element.querySelector(`[data-word="${name}"]`).textContent = words(`ui.boxes.flags.${name}`);
      }
    },
  };
}
