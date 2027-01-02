/**
 * The two chips that tell a person's label from a model suggestion, the same in every place and for every
 * annotation type: **solid with a person glyph = a person decided; outlined with a level icon and word = the model
 * guessed and nobody has decided yet**.
 *
 * - The chip of a person's label is filled with the class colour, with the person glyph and the name in the black
 *   or white that reads on it. A small mark says how the label came from a suggestion: a check (accepted), a
 *   pencil (corrected); a label accepted in a batch has a muted glyph and the tag "Batch" (it does not teach).
 * - The chip of a suggestion is neutral (never the class colour) with a dashed outline (dotted for Don't know), the
 *   class swatch and name, and the level as an icon and a word. The level is never a percentage and never colour
 *   alone: Likely has a check, Uncertain a triangle, Don't know a question mark; Don't know offers no class.
 * - Beside the level, the model score as a decimal with the mark of the language ("Likely · 0.82"), never a
 *   percentage and never rounded up (0.998 reads "0.99", not "1.00": `formatScore`); its tooltip says it is a score of the model, not a probability (`addScore`). An anomaly suggestion
 *   names its score and says the threshold ("score 0.73 · threshold 0.50"; the threshold gives way on a narrow strip,
 *   the tooltip says it whole); a suggestion without a score says "—". An image kept to measure never shows a score.
 * @module components/provenance-chip
 */

import { el } from "../shell/dom.js";
import { formatDecimal, formatScore } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { icon } from "../shell/icons.js";
import { classSwatch, onColor } from "./class-chip.js";

/** The levels of a suggestion, most sure first. */
export const LEVELS = ["likely", "uncertain", "dont_know"];
/** The icon of each level (outside the class colour, never inside it). */
export const LEVEL_ICONS = { likely: "check", uncertain: "warning", dont_know: "question" };
/** The level a suggestion has when the model is not sure which class it is. */
export const DONT_KNOW = "dont_know";
/** The mark of a person's label made from a suggestion, by provenance. */
const SOURCE_MARKS = { confirmed: "check", corrected: "edit" };

/**
 * Give the word of a level.
 * @param {string} level - `likely`, `uncertain` or `dont_know`.
 * @returns {string} the translated word.
 */
export function levelText(level) {
  return t(`ui.learn.level.${level}`);
}

/**
 * Give the name a suggestion shows for a class. In the anomaly type a defect class is said with its side first
 * ("Abnormal · Crack"); Normal is the reserved class and says only "Normal".
 * @param {{name: string, reserved?: boolean}} item - the suggested class.
 * @param {boolean} anomaly - the suggestion is of the anomaly type.
 * @returns {string} the class name, or "Abnormal · name" for a defect class of the anomaly type.
 */
function suggestedName(item, anomaly) {
  return anomaly && !item.reserved ? t("ui.learn.suggestion.abnormal", { name: item.name }) : item.name;
}

/**
 * Say in a sentence what a suggestion is, for a screen reader and for the tooltip.
 * @param {{name: string}|null} item - the suggested class (null for Don't know).
 * @param {string} level - the level.
 * @param {Array<{name: string}>} [rejected] - the classes a person rejected on the image.
 * @param {boolean} [anomaly] - the suggestion is of the anomaly type (the side is said first).
 * @returns {string} for example "Suggestion: Crack, Likely. Not a label yet" or "Suggestion: Don't know. Not a label yet".
 */
export function suggestionText(item, level, rejected = [], anomaly = false) {
  const said = item && level !== DONT_KNOW ? t("ui.learn.suggestion.is", { name: suggestedName(item, anomaly), level: levelText(level) }) : t("ui.learn.suggestion.none", { level: levelText(level) });
  const note = rejectedNote(rejected, !item);
  return note ? `${said} ${note}` : said;
}

/**
 * Say which classes a person rejected on an image, under its suggestion (words only, never a number).
 * @param {Array<{name: string}>} rejected - the classes rejected there, in the order of the suggestion.
 * @param {boolean} [none] - true when every class the model could offer was rejected (no class is suggested).
 * @returns {string} "You rejected Snow before.", "You rejected Snow and Hail before.", or "" when there is none.
 */
export function rejectedNote(rejected, none = false) {
  if (rejected.length === 0) {
    return "";
  }
  if (none) {
    return t("ui.learn.rejected_every");
  }
  const names = rejected.map((item) => item.name);
  return names.length === 1 ? t("ui.learn.rejected_single", { name: names[0] }) : t("ui.learn.rejected_several", { names: names.slice(0, -1).join(", "), last: names[names.length - 1] });
}

/**
 * Build the chip of a suggestion.
 * @param {{name: string, color: string}|null} item - the suggested class (ignored for Don't know).
 * @param {string} level - the level.
 * @param {string} [extra] - extra CSS classes (`is-mini` for the small version on thumbnails).
 * @param {Array<{name: string}>} [rejected] - the classes a person rejected on the image (the tooltip says so).
 * @param {boolean} [anomaly] - the suggestion is of the anomaly type: "Abnormal · Crack · Likely", "Normal · Uncertain".
 * @returns {HTMLElement} the chip, a `<span>` with the whole sentence as its tooltip.
 */
export function suggestionChip(item, level, extra = "", rejected = [], anomaly = false) {
  const named = item && level !== DONT_KNOW ? item : null;
  const said = suggestionText(item, level, rejected, anomaly);
  return el(
    "span",
    { class: `suggest-chip is-${level} ${extra}`.trim(), title: said, role: "img", "aria-label": said },
    named ? classSwatch(named) : null,
    named ? el("span", { class: "suggest-name", text: suggestedName(named, anomaly) }) : null,
    el("span", { class: "suggest-level" }, el("span", { class: "suggest-icon", "aria-hidden": "true" }, icon(LEVEL_ICONS[level])), el("span", { class: "suggest-word", text: levelText(level) })),
  );
}

/**
 * Give the words of the model score of a suggestion: the short text beside the level and the sentence of its tooltip.
 * @param {{value: ?number, threshold?: ?number, anomaly?: boolean}} score - the score (null when the suggestion has
 *   none: a hard mask, "None of these"); in the anomaly type how different from Normal the image is, with the
 *   threshold of the version on that scale (null without one).
 * @returns {{text: string, said: string, threshold?: string}} for example `{text: "0.82", said: "Model score 0.82:
 *   ..."}`, or "—" and why; in the anomaly type the named score ("score 0.73") and the words of the threshold
 *   ("threshold 0.50").
 */
export function scoreWords(score) {
  if (score.anomaly) {
    if (score.value == null || score.threshold == null) {
      return { text: "—", said: t("ui.learn.score.said_no_threshold") };
    }
    const values = { score: formatScore(score.value), threshold: formatDecimal(score.threshold) };
    // the word names the number: an anomaly score says how different from Normal, not how sure the model is
    return { text: t("ui.learn.score.anomaly_short", values), threshold: t("ui.learn.score.threshold", values), said: t("ui.learn.score.said_anomaly", values) };
  }
  if (score.value == null) {
    return { text: "—", said: t("ui.learn.score.said_none") };
  }
  const shown = formatScore(score.value);
  return { text: shown, said: t("ui.learn.score.said", { score: shown }) };
}

/**
 * Add the model score beside the level of a suggestion chip and say it in its tooltip and accessible name.
 * @param {HTMLElement} chip - the chip (`suggestionChip` or `setSuggestionChip`).
 * @param {?{value: ?number, threshold?: ?number, anomaly?: boolean}} score - the score (`scoreWords`), or null on
 *   an image kept to measure: nothing is added.
 * @returns {HTMLElement} the same chip.
 */
export function addScore(chip, score) {
  if (!score) {
    return chip;
  }
  const words = scoreWords(score);
  const parts = [el("span", { class: "suggest-score", text: words.text })];
  if (words.threshold) {
    parts.push(el("span", { class: "suggest-threshold", text: words.threshold }));
  }
  chip.querySelector(".suggest-level")?.append(...parts);
  const said = `${chip.title}. ${words.said}`;
  chip.title = said;
  chip.setAttribute("aria-label", said);
  return chip;
}

/**
 * Build the chip of a suggested set of classes (several classes per image): one level, the swatch and name of each.
 * @param {Array<{name: string, color: string}>} shown - the classes of the set, or a "None of these" stand-in.
 * @param {string} level - the level.
 * @param {Array<{name: string}>} [rejected] - the classes a person rejected on the image.
 * @returns {HTMLElement} the chip; the chip of Don't know when the level is Don't know.
 */
export function setSuggestionChip(shown, level, rejected = []) {
  const chip = suggestionChip(shown[0], level, "", rejected);
  const name = chip.querySelector(".suggest-name");
  if (!name) {
    return chip;
  }
  const names = shown.map((item) => item.name).join(", ");
  name.before(...shown.slice(1).map((item) => classSwatch(item)));
  name.textContent = names;
  const said = suggestionText({ name: names }, level, rejected);
  chip.title = said;
  chip.setAttribute("aria-label", said);
  return chip;
}

/**
 * Say in a sentence what a person's label is, for a screen reader and for the tooltip.
 * @param {{name: string}} item - the class.
 * @param {string} [source] - the provenance (`human`, `confirmed`, `corrected`, `accepted_batch`).
 * @param {string|null} [via] - `import` for a label that came with an imported dataset.
 * @returns {string} for example "Labeled by a person: Crack. Accepted from a suggestion".
 */
export function personText(item, source = "human", via = null) {
  const parts = [t("ui.provenance.person", { name: item.name })];
  if (source === "confirmed") {
    parts.push(t("ui.provenance.confirmed"));
  } else if (source === "corrected") {
    parts.push(t("ui.provenance.corrected"));
  } else if (source === "accepted_batch") {
    parts.push(t("ui.provenance.batch"));
  } else if (via === "import") {
    parts.push(t("ui.provenance.imported"));
  }
  return parts.join(". ");
}

/**
 * Build the chip of a person's label: the class colour as the fill, the person glyph and the name.
 * @param {{name: string, color: string}} item - the class.
 * @param {Object} [options] - how to draw it.
 * @param {string} [options.source] - the provenance; `confirmed` and `corrected` add a mark, `accepted_batch` mutes
 *   the glyph and adds the tag "Batch".
 * @param {string|null} [options.via] - `import` for an imported label (said in the tooltip).
 * @param {string} [options.extra] - extra CSS classes (`is-mini` on thumbnails).
 * @returns {HTMLElement} the chip, a `<span>` with the whole sentence as its tooltip.
 */
export function personChip(item, { source = "human", via = null, extra = "" } = {}) {
  const mark = SOURCE_MARKS[source];
  const batch = source === "accepted_batch";
  return el(
    "span",
    {
      class: `person-chip ${batch ? "is-batch" : ""} ${extra}`.replace(/\s+/g, " ").trim(),
      style: `--c: ${item.color}; --on-c: ${onColor(item.color)}`,
      title: personText(item, source, via),
    },
    el("span", { class: "person-glyph", "aria-hidden": "true" }, icon("person"), mark ? el("span", { class: "person-mark" }, icon(mark)) : null),
    el("span", { class: "person-name", text: item.name }),
    batch ? el("span", { class: "person-tag", text: t("ui.provenance.batch_tag") }) : null,
  );
}
