/**
 * The two ends of the slider every bar of suggestions shares, whatever the shape ("Few and sure" and "Many and
 * risky"). The slider alone decides how many suggestions of the image are shown: the level chips over the list pick
 * the images, so the bar has no level toggles of its own.
 * @module components/review/review-levels
 */

import { el } from "../../shell/dom.js";
import { t } from "../../shell/i18n.js";

/**
 * Build the two ends of the slider into the state of the bar (`few` and `many`).
 * @param {Object} s - the state of the bar.
 */
export function buildEnds(s) {
  s.few = el("span", { class: "threshold-end" });
  s.many = el("span", { class: "threshold-end" });
}

/**
 * Write the words of the two ends of the slider.
 * @param {Object} s - the state of the bar (`few` and `many`).
 * @param {{few: string, many: string}} words - the text keys of the two ends.
 */
export function paintEnds(s, words) {
  s.few.textContent = t(words.few);
  s.many.textContent = t(words.many);
}

/**
 * Give the focus back to where it was before a question of the bar opened (Shift+A asks from the image).
 * @param {Object} s - the state of the bar (`askFrom`, the element that had the focus).
 */
export function returnFocus(s) {
  const from = s.askFrom;
  s.askFrom = null;
  if (from && from.isConnected && typeof from.focus === "function") {
    from.focus();
  }
}
