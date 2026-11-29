/**
 * The chip of a class: a swatch in the class colour, a border in the same colour and the name as text, so the
 * colour is decoration and the name always carries the meaning.
 * @module components/class-chip
 */

import { el } from "../shell/dom.js";

/** The shape of a class by position (six shapes, cycling); with the number it makes the class code. */
export const SHAPES = ["circle", "square", "triangle", "diamond", "hexagon", "pentagon"];

/**
 * Black or white text for a class colour: whichever has the higher WCAG contrast (at least 4.5:1 for every
 * colour of the palette, which `tests/rules/test_contrast.py` checks with the same rule).
 * @param {string} color - "#rrggbb".
 * @returns {string} "#000000" or "#ffffff".
 */
export function onColor(color) {
  const channels = [1, 3, 5].map((start) => {
    const value = parseInt(color.slice(start, start + 2), 16) / 255;
    return value <= 0.03928 ? value / 12.92 : ((value + 0.055) / 1.055) ** 2.4;
  });
  const luminance = 0.2126 * channels[0] + 0.7152 * channels[1] + 0.0722 * channels[2];
  // contrast with black is (L + 0.05) / 0.05 and with white 1.05 / (L + 0.05)
  return (luminance + 0.05) * (luminance + 0.05) > 0.0525 ? "#000000" : "#ffffff";
}

/**
 * The 0-based position of a class in its project, which gives it its number and shape.
 * @param {Array<{id: string}>|Map<string, Object>} classes - the classes in project order (a Map keeps its insertion order).
 * @param {string} id - the class id.
 * @returns {number|null} the position, or null when the class is not in the list.
 */
export function classPosition(classes, id) {
  const ids = classes instanceof Map ? [...classes.keys()] : classes.map((item) => item.id);
  const index = ids.indexOf(id);
  return index < 0 ? null : index;
}

/**
 * Build the swatch of a class: its shape in a ring, in the class colour, with the class number inside.
 * @param {{color: string}} item - the class.
 * @param {number|null} [index] - the 0-based position of the class in its project; without it the swatch is a
 *   plain circle with no number.
 * @param {string} [extra] - extra CSS classes.
 * @returns {HTMLElement} the swatch, hidden from assistive technology (the name carries the meaning).
 */
export function classSwatch(item, index = null, extra = "") {
  const attrs = { class: `class-swatch ${extra}`.trim(), "aria-hidden": "true", style: `--c: ${item.color}; --on-c: ${onColor(item.color)}` };
  if (index === null) {
    return el("span", attrs);
  }
  attrs["data-shape"] = SHAPES[index % SHAPES.length];
  attrs["data-code"] = String(index + 1);
  return el("span", attrs, el("span", { class: "class-code", text: String(index + 1) }));
}

/**
 * Build the chip of a class.
 * @param {{name: string, color: string}} item - the class.
 * @param {number|null} [index] - the 0-based position of the class in its project (adds the code).
 * @returns {HTMLElement} the chip, a `<span>` (the caller wraps it in a list item if needed).
 */
export function classChip(item, index = null) {
  return el(
    "span",
    { class: "class-chip", style: `--c: ${item.color}` },
    classSwatch(item, index),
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
