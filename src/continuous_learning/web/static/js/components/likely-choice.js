/**
 * The Likely level a person chose in Evaluate ("Use this level for the next round"), as Train and Label review show
 * it: one quiet line that says how many images kept to measure the level answers as Likely and how many of those are
 * right, with the interval, and links to Evaluate where it is changed. The words of the shares are rounded down, and a
 * share is never written without its count.
 * @module components/likely-choice
 */

import { el } from "../shell/dom.js";
import { formatNumber, formatPercent } from "../shell/format.js";
import { currentLocale, t } from "../shell/i18n.js";
import { projectHref } from "../shell/routes.js";

/**
 * Write a share rounded down to a whole percent, so 99.6% right never reads as 100%.
 * @param {number} share - from 0 to 1.
 * @returns {string} for example "96%".
 */
export function percentDown(share) {
  return formatPercent(Math.floor(share * 100 + 1e-9) / 100);
}

/**
 * Write a share asked for as it was typed, with a tenth when it has one (99.5%).
 * @param {number} share - from 0 to 1.
 * @returns {string} for example "95%" or "99.5%".
 */
export function targetPercent(share) {
  return new Intl.NumberFormat(currentLocale(), { style: "percent", maximumFractionDigits: 1 }).format(share);
}

/**
 * Write the share of right answers with its interval.
 * @param {{value: number, low: number, high: number}} accuracy - the estimate.
 * @returns {string} for example "96% right (91 to 98%)".
 */
export function rightText(accuracy) {
  return t("ui.likely.right", { value: percentDown(accuracy.value), low: percentDown(accuracy.low), high: percentDown(accuracy.high) });
}

/**
 * Write how many images a level answers as Likely, with the count first.
 * @param {{n: number, coverage: number}} row - a row of the curve.
 * @param {number} total - the images kept to measure the curve was drawn on.
 * @returns {string} for example "74 of 150 images (49%)".
 */
export function coverText(row, total) {
  return t("ui.likely.cover", { count: row.n, shown: formatNumber(row.n), total: formatNumber(total), share: percentDown(row.coverage) });
}

/**
 * Pick the choice made last among the versions.
 * @param {Array<Object>} cards - the version cards (`likely_choice` on those that have one).
 * @returns {Object|null} `{model, choice}`, or null when no version has one.
 */
export function latestChoice(cards) {
  const chosen = (cards ?? []).filter((card) => card.likely_choice);
  chosen.sort((a, b) => String(b.likely_choice.chosen_at).localeCompare(String(a.likely_choice.chosen_at)));
  return chosen.length === 0 ? null : { model: chosen[0].number, choice: chosen[0].likely_choice };
}

/**
 * Write the line of a choice.
 * @param {number} model - the version it was chosen on.
 * @param {Object} choice - `likely_choice` of the card.
 * @param {string} type - the annotation type (the anomaly type answers Likely abnormal).
 * @param {boolean} [short] - only the share right, for the review of Label where height is short.
 * @returns {string} the sentence.
 */
export function choiceText(model, choice, type, short = false) {
  if (short) {
    return t("ui.likely.chosen_short", { model, right: rightText(choice.accuracy) });
  }
  const words = { model, cover: coverText(choice, choice.measured), right: rightText(choice.accuracy) };
  const key = type === "anomaly" ? "ui.likely.chosen_anomaly" : "ui.likely.chosen";
  const target = choice.target ? ` ${t("ui.likely.chosen_target", { target: targetPercent(choice.target) })}` : "";
  return t(key, words) + target;
}

/**
 * Draw the line of a choice, or hide it.
 * @param {Object} note - `createLikelyNote`.
 * @param {number|null} model - the version the choice was made on; null hides the line.
 * @param {Object|null} [choice] - `likely_choice` of the card; none hides the line.
 */
export function showNote(note, model, choice = null) {
  note.element.hidden = model === null || !choice;
  note.text.textContent = note.element.hidden ? "" : choiceText(model, choice, note.type, note.short);
}

/**
 * Create the line Train and Label review show; it stays hidden until a choice is given.
 * @param {string} projectId - the project.
 * @param {string} type - the annotation type.
 * @param {boolean} [short] - the short sentence (Label review).
 * @returns {{element: HTMLElement, show: Function}} `show(model, choice)` draws it (`showNote`), `show(null)` hides it.
 */
export function createLikelyNote(projectId, type, short = false) {
  const text = el("span");
  const link = el("a", { class: "btn btn-link btn-sm likely-note-link", href: projectHref(projectId, "evaluate"), text: t("ui.likely.change") });
  const note = { type, short, text, element: el("p", { class: "muted likely-note", role: "note", hidden: true }, text, " ", link) };
  note.show = showNote.bind(null, note);
  return note;
}
