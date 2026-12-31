/**
 * The Likely level a person chose in Evaluate ("Use this level for the next round"), as Train and Label review show
 * it: one quiet line that says how many images kept to measure the level answers as Likely and how many of those are
 * right, with the interval, and links to Evaluate where it is changed. The choice is kept as a target share right; the
 * next version turns it into its own level, and its card says which level it used (`usedText`). Every screen writes
 * the shares one way: the share of images answered Likely is rounded as usual (it is a count, not a claim of quality),
 * the share right and the low end of its interval are rounded down and the high end up, so an interval never reads
 * narrower than it was measured. A share is never written without its count.
 * @module components/likely-choice
 */

import { el } from "../shell/dom.js";
import { formatNumber, formatPercent } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { projectHref } from "../shell/routes.js";
import { ANOMALY } from "../shell/types.js";

/**
 * Write a share rounded down to a whole percent, so 99.6% right never reads as 100%.
 * @param {number} share - from 0 to 1.
 * @returns {string} for example "96%".
 */
export function percentDown(share) {
  return formatPercent(Math.floor(share * 100 + 1e-9) / 100);
}

/**
 * Write a share rounded up to a whole percent, for the high end of an interval: 90.9% reads 91%, never 90%.
 * @param {number} share - from 0 to 1.
 * @returns {string} for example "91%".
 */
export function percentUp(share) {
  return formatPercent(Math.ceil(share * 100 - 1e-9) / 100);
}

/**
 * Write a share asked for as it was typed, with a tenth when it has one (99.5%).
 * @param {number} share - from 0 to 1.
 * @returns {string} for example "95%" or "99.5%".
 */
export function targetPercent(share) {
  return formatPercent(share, 1);
}

/**
 * Write the share of right answers with its interval.
 * @param {{value: number, low: number, high: number}} accuracy - the estimate.
 * @returns {string} for example "96% right (91 to 99%)": the value and the low end rounded down, the high end up.
 */
export function rightText(accuracy) {
  return t("ui.likely.right", { value: percentDown(accuracy.value), low: percentDown(accuracy.low), high: percentUp(accuracy.high) });
}

/**
 * Write how many images a level answers as Likely, with the count first.
 * @param {{n: number, coverage: number}} row - a row of the curve.
 * @param {number} total - the images kept to measure the curve was drawn on.
 * @returns {string} for example "74 of 150 images (49%)", the share rounded as usual (123 of 130 reads 95%).
 */
export function coverText(row, total) {
  return t("ui.likely.cover", { count: row.n, shown: formatNumber(row.n), total: formatNumber(total), share: formatPercent(row.coverage) });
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

/** The sentence of a choice, by the type: with the counts of the images that chose the level, or counted apart. */
const CHOSEN = { images: "ui.likely.chosen", anomaly: "ui.likely.chosen_anomaly" };
const CHOSEN_APART = { images: "ui.likely.chosen_apart", anomaly: "ui.likely.chosen_apart_anomaly" };

/**
 * Write the line of a choice, with the counts the preview showed: counted apart (`cross_fitted`, each image answered
 * with the level found on the other images) when the choice kept them, else the counts of the images that chose it.
 * @param {number} model - the version it was chosen on.
 * @param {Object} choice - `likely_choice` of the card.
 * @param {string} type - the annotation type (the anomaly type answers Likely abnormal).
 * @param {boolean} [short] - only the share right, for the review of Label where height is short.
 * @returns {string} the sentence.
 */
export function choiceText(model, choice, type, short = false) {
  const apart = choice.cross_fitted?.accuracy ? choice.cross_fitted : null;
  const counted = apart ?? choice;
  if (short) {
    return t(apart ? "ui.likely.chosen_short_apart" : "ui.likely.chosen_short", { model, right: rightText(counted.accuracy) });
  }
  const words = { model, cover: coverText(counted, choice.measured), right: rightText(counted.accuracy) };
  const keys = apart ? CHOSEN_APART : CHOSEN;
  const key = type === ANOMALY ? keys.anomaly : keys.images;
  const target = choice.target ? ` ${t("ui.likely.chosen_target", { target: targetPercent(choice.target) })}` : "";
  return t(key, words) + target;
}

/** The sentence of a version that has no Likely level of its own, by the status of its calibration. */
const NO_LEVEL = { too_few_examples: "ui.likely.none_few", unreachable: "ui.likely.none_unreachable" };

/** The sentence of a version that kept its own level, by the reason the target was not used. */
const OWN_REASONS = { unreachable: "ui.likely.used_unreachable", not_enough_data: "ui.likely.used_short" };

/** The reason of a version whose target is reached only on the images that chose the level. */
const APART_REASON = "unreachable_apart";

/**
 * Write the Likely level a version used: the one that reaches the target chosen on an earlier version, or its own
 * with the reason the target could not be used. The counts are the cross-fitted ones (`cross_fitted`: each image
 * answered with the level the target gives on the other images). A target reached only on the images that chose the
 * level (too few answers counted apart) is not used, and the sentence gives the count apart; a version made before
 * that rule gives the counts on the images that chose the level, said to be so, with the count apart.
 * @param {number} model - the version.
 * @param {Object|null|undefined} used - `likely_level` of its card.
 * @param {string} type - the annotation type (the anomaly type answers Likely abnormal).
 * @param {{status?: string, min_support?: number, examples?: number, checking?: boolean}|null} [own] - how the version
 *   calibrated its own level (`head.likely`, with the examples it set it on; `checking` for the validation examples of
 *   a fine-tune): a version with no level says why.
 * @returns {string} the sentence, or "" for a version made before the level was kept and for one with no level and
 *   no reason given here.
 */
export function usedText(model, used, type, own = null) {
  if (!used) {
    return "";
  }
  if (used.target === null || used.target === undefined) {
    const none = own && used.level === null ? NO_LEVEL[own.status] : undefined;
    if (none === NO_LEVEL.too_few_examples && !own.min_support) {
      return t("ui.likely.none_few_plain", { model, n: own.examples ?? 0 });  // a version made before the minimum was kept
    }
    const key = none === NO_LEVEL.too_few_examples && own.checking ? "ui.likely.none_few_checking" : none;
    if (key) {
      return t(key, { model, min: own.min_support, n: own.examples ?? 0 });
    }
    return used.level === null ? "" : t("ui.likely.used_own", { model });  // no level: its card says why there is none
  }
  const words = { model, from: used.from_model, target: targetPercent(used.target) };
  const apart = used.cross_fitted;
  if (used.source === "target" && apart?.accuracy) {
    const key = type === ANOMALY ? "ui.likely.used_target_cross_fitted_anomaly" : "ui.likely.used_target_cross_fitted";
    return t(key, { ...words, cover: coverText(apart, used.measured), right: rightText(apart.accuracy) });
  }
  if (used.source === "target" && used.accuracy) {
    const key = type === ANOMALY ? "ui.likely.used_target_anomaly" : "ui.likely.used_target";
    const counted = apart ? t(apartKey(type), { cover: coverText(apart, used.measured) }) : "";
    const same = apart ? ` ${t("ui.likely.same_images")} ${counted}` : "";  // too few answers counted apart
    return t(key, { ...words, cover: coverText(used, used.measured), right: rightText(used.accuracy) }) + same;
  }
  if (used.reason === APART_REASON && apart) {
    const key = type === ANOMALY ? "ui.likely.used_unreachable_apart_anomaly" : "ui.likely.used_unreachable_apart";
    return t(key, { ...words, cover: coverText(apart, used.measured) });
  }
  return t(OWN_REASONS[used.reason] ?? OWN_REASONS.unreachable, words);
}

/**
 * Give the sentence of the Likely answers counted apart, by type.
 * @param {string} type - the annotation type (the anomaly type answers Likely abnormal).
 * @returns {string} the key of the sentence.
 */
function apartKey(type) {
  return type === ANOMALY ? "ui.likely.apart_count_anomaly" : "ui.likely.apart_count";
}

/**
 * Draw the line of a choice and of the level the version used, or hide it.
 * @param {Object} note - `createLikelyNote`.
 * @param {number|null} model - the version; null hides the line.
 * @param {Object|null} [choice] - `likely_choice` of the card.
 * @param {Object|null} [used] - `likely_level` of the card, shown when it came from a target.
 */
export function showNote(note, model, choice = null, used = null) {
  const parts = model === null ? [] : [used?.target ? usedText(model, used, note.type) : "", choice ? choiceText(model, choice, note.type, note.short) : ""].filter(Boolean);
  note.element.hidden = parts.length === 0;
  note.text.textContent = parts.join(" ");
}

/**
 * Create the line Train and Label review show; it stays hidden until a choice is given.
 * @param {string} projectId - the project.
 * @param {string} type - the annotation type.
 * @param {boolean} [short] - the short sentence (Label review).
 * @returns {{element: HTMLElement, show: Function}} `show(model, choice, used)` draws it (`showNote`), `show(null)` hides it.
 */
export function createLikelyNote(projectId, type, short = false) {
  const text = el("span");
  const link = el("a", { class: "btn btn-link btn-sm likely-note-link", href: projectHref(projectId, "evaluate"), text: t("ui.likely.change") });
  const note = { type, short, text, element: el("p", { class: "muted likely-note", role: "note", hidden: true }, text, " ", link) };
  note.show = showNote.bind(null, note);
  return note;
}
