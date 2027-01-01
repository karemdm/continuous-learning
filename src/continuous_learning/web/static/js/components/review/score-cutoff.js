/**
 * The score of the slider of the bars of boxes and of masks: the score of the model from which suggestions are
 * shown, written as a decimal of the language (0,25 in pt, 0.25 in en, never a percentage), that the person can
 * also type, between two steps too; a mark on the slider where Likely starts; and "Accept all above 0,25…", the
 * action that accepts every suggestion of the scope from that score, Uncertain ones too, after the batch dialog asks.
 *
 * The bar keeps its steps (`steps`, ascending from 0) and its place (`place`); a typed score sits in `typed` until
 * the slider moves again (`[` and `]` keep moving by steps from the step at or below it). Both are kept per project
 * in the browser, so a typed score is still there when the person comes back. Every step is a hundredth at or below
 * the score of a suggestion (`stepBelow`), so the suggestion stays shown at its own step, and the number written is
 * always the cutoff applied and sent: a step with two decimals, a typed score with up to four. A suggestion is shown
 * and accepted from a cutoff at or below its score, on the screen and on the server alike.
 * @module components/review/score-cutoff
 */

import { el } from "../../shell/dom.js";
import { formatDecimal } from "../../shell/format.js";
import { t } from "../../shell/i18n.js";
import { readSetting, writeSetting } from "../../shell/store.js";

/** The example of the help of the field, written with the decimal mark of the language. */
const EXAMPLE = 0.25;

/** The most decimals a typed score keeps (and the field writes back). */
const TYPED_DIGITS = 4;

/**
 * Build the field of the score, the Likely mark and the "above" button into the state of a bar.
 * @param {Object} s - the state of the bar (its `slider` is wrapped in a track that holds the mark).
 * @param {Function} typed - called after the person typed a score the bar takes.
 */
export function buildCutoff(s, typed) {
  s.typed = null;
  s.likelyFrom = null;
  s.scopeCount = 0;
  s.afterType = typed;
  s.cutoff = el("input", { type: "text", inputmode: "decimal", class: "input threshold-score", autocomplete: "off", spellcheck: "false", onchange: () => typeCutoff(s), onkeydown: (event) => onCutoffKey(s, event) });
  s.likelyMark = el("span", { class: "threshold-likely", hidden: true });
  s.track = el("span", { class: "threshold-track" }, s.slider, s.likelyMark);
  s.above = el("button", { type: "button", class: "btn btn-link btn-sm threshold-above", hidden: true, onclick: () => s.onAbove(cutoffOf(s)) });
}

/**
 * Round a score down to some decimals, never above it.
 * @param {number} score - the score, from 0 to 1.
 * @param {number} [digits=2] - the decimals to keep.
 * @returns {number} the highest number of that many decimals not above the score.
 */
export function stepBelow(score, digits = 2) {
  const scale = 10 ** digits;
  // 0.29 * 100 is 28.999…: a score that already has the decimals keeps them
  let units = Math.round(score * scale);
  if (units / scale > score) {
    units -= 1;
  }
  return Math.max(units, 0) / scale;
}

/**
 * Write a cutoff with the decimal mark of the language and every decimal it has: two for a step, up to four typed.
 * @param {number} value - the cutoff.
 * @returns {string} for example "0,88" or "0,8858" in pt.
 */
export function cutoffText(value) {
  let digits = 2;
  while (digits < TYPED_DIGITS && stepBelow(value, digits) !== value) {
    digits += 1;
  }
  return formatDecimal(value, digits);
}

/**
 * Give the score from which the bar shows suggestions: the one typed, else the one of the step.
 * @param {Object} s - the state of the bar.
 * @returns {number} the score.
 */
export function cutoffOf(s) {
  return s.typed ?? s.steps[s.place];
}

/**
 * Read a score typed with either decimal mark.
 * @param {string} text - what the person typed, e.g. "0,25" or ".25".
 * @returns {number|null} the score from 0 to 1 with at most four decimals (more are cut, never rounded up), or null
 *   when it is not one.
 */
export function parseCutoff(text) {
  const clean = String(text).trim().replace(",", ".");
  const value = Number(clean);
  return clean !== "" && Number.isFinite(value) && value >= 0 && value <= 1 ? stepBelow(value, TYPED_DIGITS) : null;
}

/**
 * Find the step at or below a score.
 * @param {number[]} steps - the steps, ascending from 0.
 * @param {number} value - the score.
 * @returns {number} the index of the highest step not above the score.
 */
export function placeOf(steps, value) {
  let place = 0;
  steps.forEach((step, index) => {
    if (step <= value) {
      place = index;
    }
  });
  return place;
}

/**
 * Give where the place and the typed score are kept: per project (`s.key`) and per version that suggests (`s.model`),
 * since a score of one version means nothing for the next one.
 * @param {Object} s - the state of the bar.
 * @returns {string} the key of the setting.
 */
function cutoffKey(s) {
  return s.model === null || s.model === undefined ? s.key : `${s.key}_m${s.model}`;
}

/**
 * Keep the place of the slider and the typed score in the browser, per project and version (`cutoffKey`).
 * @param {Object} s - the state of the bar.
 */
export function saveCutoff(s) {
  writeSetting(cutoffKey(s), String(s.place));
  writeSetting(`${cutoffKey(s)}_typed`, s.typed === null ? "" : String(s.typed));
}

/**
 * Put back the place and the typed score kept in the browser for the version that suggests, as far as the steps
 * reach: a typed score that is now one of the steps becomes that step; another version starts from the lowest step.
 * @param {Object} s - the state of the bar, with its new `steps`.
 */
export function restoreCutoff(s) {
  const saved = Number(readSetting(cutoffKey(s), "0"));
  s.place = Math.max(0, Math.min(s.steps.length - 1, Number.isFinite(saved) ? saved : 0));
  const value = parseCutoff(readSetting(`${cutoffKey(s)}_typed`, "") ?? "");
  s.typed = null;
  if (value !== null) {
    s.place = placeOf(s.steps, value);
    s.typed = s.steps[s.place] === value ? null : value;
  }
}

/**
 * Take the score the person typed: the slider goes to the step at or below it and the bar shows from it; a text
 * that is not a score puts the current one back.
 * @param {Object} s - the state of the bar.
 */
function typeCutoff(s) {
  const value = parseCutoff(s.cutoff.value);
  if (value !== null) {
    s.place = placeOf(s.steps, value);
    s.typed = s.steps[s.place] === value ? null : value;
    s.afterType();
  }
  s.cutoff.value = cutoffText(cutoffOf(s));
}

/**
 * Enter takes the score, Escape puts the current one back; the keys of the screen never act from the field.
 * @param {Object} s - the state of the bar.
 * @param {KeyboardEvent} event - the key.
 */
function onCutoffKey(s, event) {
  event.stopPropagation();
  if (event.key === "Enter") {
    event.preventDefault();
    typeCutoff(s);
  } else if (event.key === "Escape") {
    s.cutoff.value = cutoffText(cutoffOf(s));
  }
}

/**
 * Place the mark where Likely starts: at the first step from which every suggestion shown is Likely.
 * @param {Object} s - the state of the bar.
 * @param {boolean} on - the slider is in view.
 * @returns {string} the sentence of where Likely starts, or "" when the mark is not there.
 */
function paintLikely(s, on) {
  const from = s.likelyFrom;
  const last = s.steps.length - 1;
  const index = from === null ? -1 : s.steps.findIndex((step) => step >= from);
  s.likelyMark.hidden = !on || last < 1 || index < 0;
  if (s.likelyMark.hidden) {
    return "";
  }
  // the slider runs from few (left, the last step) to many (right, step 0)
  s.likelyMark.style.setProperty("--at", String((last - index) / last));
  return t("ui.threshold.score.likely", { score: formatDecimal(from) });
}

/**
 * Draw the field of the score, the Likely mark and "Accept all above 0,25…".
 * @param {Object} s - the state of the bar.
 * @param {boolean} on - the slider is in view (masks without scores have none).
 */
export function paintCutoff(s, on) {
  const value = cutoffOf(s);
  if (document.activeElement !== s.cutoff || !on) {
    s.cutoff.value = cutoffText(value);
  }
  s.cutoff.setAttribute("aria-label", t("ui.threshold.score.label"));
  s.cutoff.disabled = !on;
  const likely = paintLikely(s, on);
  s.cutoff.title = [t("ui.threshold.score.help", { example: formatDecimal(EXAMPLE) }), likely].filter(Boolean).join(" ");
  s.above.textContent = t("ui.likelybatch.above", { score: cutoffText(value) });
  s.above.title = t("ui.likelybatch.above_help", { score: cutoffText(value) });
  s.above.hidden = !on || value <= 0 || s.scopeCount === 0;
}

/**
 * Take what the scope says about scores: how many suggestions it has to review and where Likely starts.
 * @param {Object} s - the state of the bar.
 * @param {{count: number, likelyFrom: ?number}} info - the suggestions of the scope and the score of Likely (null
 *   while the version cannot call any suggestion Likely).
 */
export function setCutoffInfo(s, info) {
  s.scopeCount = info.count;
  s.likelyFrom = Number.isFinite(info.likelyFrom) ? info.likelyFrom : null;
}
