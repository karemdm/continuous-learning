/**
 * The level toggles and the two ends of the slider every bar of suggestions shares, whatever the shape: the buttons
 * of Likely and Uncertain (at least one stays on, the choice is kept per project), "Show more" and their words.
 * @module components/review/review-levels
 */

import { el } from "../../shell/dom.js";
import { t } from "../../shell/i18n.js";
import { icon } from "../../shell/icons.js";
import { writeSetting } from "../../shell/store.js";
import { LEVEL_ICONS, levelText } from "../provenance-chip.js";

/**
 * Build the level toggles and the two ends of the slider into the state of the bar (`levelButtons`, `toggles`,
 * `few` and `many`).
 * @param {Object} s - the state of the bar (`shownLevels`, `levelsKey` and `onLevels`).
 * @param {string[]} levels - every level, in the order of the toggles.
 * @param {Function} paint - draws the bar again, given the state.
 */
export function buildLevels(s, levels, paint) {
  s.levelButtons = new Map(levels.map((level) => [level, el("button", { type: "button", class: "btn btn-secondary btn-sm threshold-level", onclick: () => toggleLevel(s, level, levels, paint) }, el("span", { "aria-hidden": "true" }, icon(LEVEL_ICONS[level])), el("span", { class: "threshold-level-word" }))]));
  s.toggles = el("div", { class: "threshold-levels", role: "group" }, ...s.levelButtons.values());
  s.few = el("span", { class: "threshold-end" });
  s.many = el("span", { class: "threshold-end" });
}

/**
 * Turn every level on (the first half of "Show more") and tell the screen when one was off.
 * @param {Object} s - the state of the bar.
 * @param {string[]} levels - every level.
 */
export function showAllLevels(s, levels) {
  if (s.shownLevels.size < levels.length) {
    s.shownLevels = new Set(levels);
    writeSetting(s.levelsKey, levels.join(","));
    s.onLevels(new Set(s.shownLevels));
  }
}

/**
 * Turn a level on or off (at least one stays on) and tell the screen.
 * @param {Object} s - the state of the bar.
 * @param {string} level - `likely` or `uncertain`.
 * @param {string[]} levels - every level, in the order they are kept.
 * @param {Function} paint - draws the bar again, given the state.
 */
export function toggleLevel(s, level, levels, paint) {
  const next = new Set(s.shownLevels);
  if (next.has(level)) {
    next.delete(level);
  } else {
    next.add(level);
  }
  if (next.size === 0) {
    return;
  }
  s.shownLevels = next;
  writeSetting(s.levelsKey, levels.filter((item) => next.has(item)).join(","));
  paint(s);
  s.onLevels(new Set(next));
}

/**
 * Draw the level toggles and the two ends of the slider.
 * @param {Object} s - the state of the bar.
 * @param {Object} words - the keys of the texts: `levels` (the group), `few` and `many` (the two ends).
 */
export function paintLevels(s, words) {
  s.toggles.setAttribute("aria-label", t(words.levels));
  for (const [level, button] of s.levelButtons) {
    button.setAttribute("aria-pressed", String(s.shownLevels.has(level)));
    button.setAttribute("aria-label", levelText(level));
    button.title = levelText(level);
    button.lastChild.textContent = levelText(level);
  }
  s.few.textContent = t(words.few);
  s.many.textContent = t(words.many);
}
