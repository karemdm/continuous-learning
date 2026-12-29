/**
 * The chip of a class: a swatch in the class colour, a border in the same colour and the name as text, so the
 * colour is decoration and the name always carries the meaning.
 * @module components/class-chip
 */

import { el } from "../shell/dom.js";
import { t } from "../shell/i18n.js";

/**
 * Find the name and colour of a class.
 * @param {Array<{id: string, name: string, color: string}>} classes - the classes of the type.
 * @param {string} id - the class id.
 * @returns {{id: string, name: string, color: string}} the class, or a stand-in with the id as name.
 */
export function classOf(classes, id) {
  return classes.find((item) => item.id === id) ?? { id, name: id, color: "#808080" };
}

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

/** The name the first defect class of an anomaly type is given when a project is made in English. */
const SEEDED_DEFECT = "Defect";

/**
 * Tell whether a class is the first defect class of an anomaly type with the name it was given in English.
 * @param {{name: string, type?: string}} item - the class (with the annotation type it belongs to).
 * @returns {boolean} true for the seeded defect class.
 */
function isSeededDefect(item) {
  return item.type === "anomaly" && item.name === SEEDED_DEFECT;
}

/**
 * Give the name of a class as the projects area shows it: the first defect class of an anomaly type, still called
 * Defect because the project was made in English, is shown in the language of the screen.
 * @param {{name: string, type?: string}} item - the class (with the annotation type it belongs to).
 * @returns {string} the name to show.
 */
export function shownClassName(item) {
  return isSeededDefect(item) ? t("ui.class.default_defect") : item.name;
}

/**
 * Give a class with the name the screen shows (see `shownClassName`), so every screen that draws it agrees; the
 * stored name is not changed. The seeded defect class reads its name in the language of the moment, so a screen
 * that draws its classes again after a change of language shows the new word without reading them again.
 * @param {{name: string, type?: string}} item - the class as the API gave it.
 * @returns {Object} a copy of the class whose `name` is the one to show.
 */
export function shownClass(item) {
  const shown = { ...item };
  if (isSeededDefect(item)) {
    Object.defineProperty(shown, "name", { enumerable: true, configurable: true, get: () => t("ui.class.default_defect") });
  }
  return shown;
}

/**
 * Build the swatch of a class: a dot in the class colour inside a ring (`--class-ring`) that keeps it visible on
 * any surface. The name always goes next to it, because colour alone is not a code for a class.
 * @param {{color: string}} item - the class.
 * @param {string} [extra] - extra CSS classes.
 * @returns {HTMLElement} the swatch, hidden from assistive technology (the name carries the meaning).
 */
export function classSwatch(item, extra = "") {
  return el("span", { class: `class-swatch ${extra}`.trim(), "aria-hidden": "true", style: `--c: ${item.color}` });
}

/**
 * Build the chip of a class.
 * @param {{name: string, color: string}} item - the class.
 * @returns {HTMLElement} the chip, a `<span>` (the caller wraps it in a list item if needed).
 */
export function classChip(item) {
  return el("span", { class: "class-chip", style: `--c: ${item.color}` }, classSwatch(item), el("span", { class: "class-chip-name", text: item.name }));
}

/** The number of class colours (`classes.PALETTE`, the tokens `--class-1` ... `--class-24`). */
export const PALETTE_SIZE = 24;

/**
 * Read the palette colours of the classes from the tokens (`--class-1` ... `--class-24`), so the colours
 * live only in `tokens.css`, where a test keeps them equal to `classes.PALETTE`.
 * @returns {string[]} the colours as "#rrggbb".
 */
export function paletteColors() {
  const style = getComputedStyle(document.documentElement);
  const colors = [];
  for (let n = 1; n <= PALETTE_SIZE; n += 1) {
    const value = style.getPropertyValue(`--class-${n}`).trim();
    if (value) {
      colors.push(value.toLowerCase());
    }
  }
  return colors;
}
