/**
 * The chip of a model suggestion: a dashed outline in the class colour (a solid one is a person's label), the
 * class colour and name, and the level in words with an icon. The level is never a percentage and never colour
 * alone: Likely has a check, Uncertain a triangle with an exclamation mark, Don't know a question mark in a
 * diamond. For Don't know the model offers no class, so the chip shows only the level.
 * @module components/suggestion-chip
 */

import { el } from "../shell/dom.js";
import { t } from "../shell/i18n.js";
import { icon } from "../shell/icons.js";
import { classSwatch } from "./class-chip.js";

/** The levels of a suggestion, most sure first. */
export const LEVELS = ["likely", "uncertain", "dont_know"];
/** The icon of each level (outside the class colour, never inside it). */
export const LEVEL_ICONS = { likely: "check", uncertain: "warning", dont_know: "question" };
/** The level a suggestion has when the model is not sure which class it is. */
export const DONT_KNOW = "dont_know";

/**
 * Give the word of a level.
 * @param {string} level - `likely`, `uncertain` or `dont_know`.
 * @returns {string} the translated word.
 */
export function levelText(level) {
  return t(`ui.learn.level.${level}`);
}

/**
 * Say in a sentence what a suggestion is, for a screen reader and for the tooltip.
 * @param {{name: string}|null} item - the suggested class (null for Don't know).
 * @param {string} level - the level.
 * @returns {string} for example "Suggestion: Crack, Likely" or "Suggestion: Don't know".
 */
export function suggestionText(item, level) {
  return item && level !== DONT_KNOW ? t("ui.learn.suggestion.is", { name: item.name, level: levelText(level) }) : t("ui.learn.suggestion.none", { level: levelText(level) });
}

/**
 * Build the chip of a suggestion.
 * @param {{name: string, color: string}|null} item - the suggested class (ignored for Don't know).
 * @param {string} level - the level.
 * @param {string} [extra] - extra CSS classes (`is-mini` for the small version on thumbnails).
 * @returns {HTMLElement} the chip, a `<span>` with the whole sentence as its tooltip.
 */
export function suggestionChip(item, level, extra = "") {
  const named = item && level !== DONT_KNOW ? item : null;
  return el(
    "span",
    {
      class: `suggest-chip is-${level} ${extra}`.trim(),
      style: named ? `--c: ${named.color}` : null,
      title: suggestionText(item, level),
    },
    named ? classSwatch(named) : null,
    named ? el("span", { class: "suggest-name", text: named.name }) : null,
    el("span", { class: "suggest-level" }, el("span", { class: "suggest-icon", "aria-hidden": "true" }, icon(LEVEL_ICONS[level])), el("span", { class: "suggest-word", text: levelText(level) })),
  );
}
