/**
 * The chip of a class: a swatch in the class colour, a border in the same colour and the name as text, so the
 * colour is decoration and the name always carries the meaning.
 * @module components/class-chip
 */

import { el } from "../shell/dom.js";

/**
 * Build the chip of a class.
 * @param {{name: string, color: string}} item - the class.
 * @returns {HTMLElement} the chip, a `<span>` (the caller wraps it in a list item if needed).
 */
export function classChip(item) {
  return el(
    "span",
    { class: "class-chip", style: `--c: ${item.color}` },
    el("span", { class: "class-swatch", "aria-hidden": "true" }),
    el("span", { class: "class-chip-name", text: item.name }),
  );
}

/**
 * Read the 12 palette colours of the classes from the tokens (`--class-1` ... `--class-12`), so the colours
 * live only in `tokens.css`, where a test keeps them equal to `classes.PALETTE`.
 * @returns {string[]} the colours as "#rrggbb".
 */
export function paletteColors() {
  const style = getComputedStyle(document.documentElement);
  const colors = [];
  for (let n = 1; n <= 12; n += 1) {
    const value = style.getPropertyValue(`--class-${n}`).trim();
    if (value) {
      colors.push(value.toLowerCase());
    }
  }
  return colors;
}
