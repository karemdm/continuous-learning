/**
 * The bar of the review of suggested masks and regions (issue #786, design of issue #203 section 5): the slider and
 * the level toggles that decide which suggestions of the image are shown, the live count and "Accept Likely in this
 * image".
 *
 * The slider and the toggles are there only when the version that suggested gives real scores (`provides_scores`):
 * their steps are the cutoffs the server places by rank of the scores of the whole scope (`thresholds` of
 * `GET .../suggestions/summary`, as for boxes), so each step adds a similar number of suggestions and the place is kept
 * per project; until the scope answers they are the scores of the suggestions of the image on screen (the number of a
 * score is never shown). For hard
 * masks every suggestion is Uncertain, so the bar leaves them out and says so. The slider only hides: nothing stored
 * changes. `[` and `]` move it one step. "Accept Likely in this image" (Shift+A) asks once and is disabled while no
 * Likely suggestion is shown. "Accept the likely..." opens the batch dialog (`box-batch.js`) for the whole scope.
 * @module components/shapes/mask-threshold
 */

import { el } from "../../shell/dom.js";
import { formatNumber } from "../../shell/format.js";
import { t } from "../../shell/i18n.js";
import { icon } from "../../shell/icons.js";
import { readSetting, writeSetting } from "../../shell/store.js";
import { LEVEL_ICONS, levelText } from "../provenance-chip.js";

/** The levels a suggested mask can have, and the order of their toggles. */
const LEVELS = ["likely", "uncertain"];

/**
 * Build the state of the bar: the options, the steps, the tally and the elements.
 * @param {Object} options - how it works (see `createMaskThreshold`).
 * @returns {Object} the state.
 */
function createState(options) {
  const levelsKey = `mask_levels_${options.projectId}`;
  const saved = readSetting(levelsKey, LEVELS.join(",")).split(",").filter((level) => LEVELS.includes(level));
  const s = { ...options, key: `mask_threshold_${options.projectId}`, levelsKey, shownLevels: new Set(saved.length > 0 ? saved : LEVELS), steps: [0], place: 0, tally: { shown: 0, total: 0, acceptable: 0 }, scored: false, asking: false, seen: "", scopeSteps: false, batchCount: 0 };
  // scopeSteps: true once the scope gave its cutoffs, the scores of the image no longer set the steps
  s.levelButtons = new Map(LEVELS.map((level) => [level, el("button", { type: "button", class: "btn btn-secondary btn-sm threshold-level", onclick: () => toggle(s, level) }, el("span", { "aria-hidden": "true" }, icon(LEVEL_ICONS[level])), el("span", { class: "threshold-level-word" }))]));
  s.toggles = el("div", { class: "threshold-levels", role: "group" }, ...s.levelButtons.values());
  s.few = el("span", { class: "threshold-end" });
  s.many = el("span", { class: "threshold-end" });
  s.slider = el("input", { type: "range", class: "threshold-range", min: "0", max: "0", step: "1", value: "0", oninput: () => move(s, s.steps.length - 1 - Number(s.slider.value)) });
  s.line = el("div", { class: "threshold-line" }, s.few, s.slider, s.many, s.toggles);
  s.count = el("span", { class: "threshold-count", role: "status", "aria-live": "polite" });
  s.more = el("button", { type: "button", class: "btn btn-link btn-sm", onclick: () => showMore(s) });
  s.accept = el("button", { type: "button", class: "btn btn-secondary btn-sm threshold-accept", onclick: () => askAcceptAll(s) });
  s.batch = el("button", { type: "button", class: "btn btn-secondary btn-sm threshold-batch", onclick: () => s.onBatch() });
  s.why = el("span", { class: "threshold-why muted", id: "threshold-why", hidden: true });
  s.accept.setAttribute("aria-describedby", s.why.id);
  s.batch.setAttribute("aria-describedby", s.why.id);
  s.note = el("p", { class: "threshold-note muted", hidden: true });
  s.ask = el("div", { class: "threshold-ask", role: "group", hidden: true });
  s.actions = el("span", { class: "threshold-actions" }, s.accept, s.batch);
  s.foot = el("div", { class: "threshold-foot" }, s.count, s.more, s.why, s.actions);
  s.element = el("div", { class: "box-threshold mask-threshold", role: "group", hidden: true }, s.line, s.note, s.foot, s.ask);
  return s;
}

/**
 * Move the slider to a place and tell the screen.
 * @param {Object} s - the state of the bar.
 * @param {number} next - the index of the cutoff: 0 shows every suggestion, the last only the best ones.
 */
function move(s, next) {
  s.place = Math.max(0, Math.min(s.steps.length - 1, next));
  if (s.scopeSteps) {
    writeSetting(s.key, String(s.place));
  }
  paint(s);
  s.onChange(s.steps[s.place]);
}

/**
 * "Show more": every level on and the slider at the lowest cutoff.
 * @param {Object} s - the state of the bar.
 */
function showMore(s) {
  if (s.shownLevels.size < LEVELS.length) {
    s.shownLevels = new Set(LEVELS);
    writeSetting(s.levelsKey, LEVELS.join(","));
    s.onLevels(new Set(s.shownLevels));
  }
  move(s, 0);
}

/**
 * Turn a level on or off (at least one stays on) and tell the screen.
 * @param {Object} s - the state of the bar.
 * @param {string} level - `likely` or `uncertain`.
 */
function toggle(s, level) {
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
  writeSetting(s.levelsKey, LEVELS.filter((item) => next.has(item)).join(","));
  paint(s);
  s.onLevels(new Set(next));
}

/**
 * Draw the slider line: the level toggles, the two ends and the slider.
 * @param {Object} s - the state of the bar.
 * @param {string} text - the count of the slider, for screen readers.
 */
function paintLine(s, text) {
  s.line.hidden = !s.scored;
  s.toggles.setAttribute("aria-label", t("ui.maskreview.levels"));
  for (const [level, button] of s.levelButtons) {
    button.setAttribute("aria-pressed", String(s.shownLevels.has(level)));
    button.setAttribute("aria-label", levelText(level));
    button.title = levelText(level);
    button.lastChild.textContent = levelText(level);
  }
  s.few.textContent = t("ui.maskreview.threshold.few");
  s.many.textContent = t("ui.maskreview.threshold.many");
  s.slider.max = String(s.steps.length - 1);
  s.slider.value = String(s.steps.length - 1 - s.place);
  s.slider.setAttribute("aria-label", t("ui.maskreview.threshold.label"));
  s.slider.setAttribute("aria-valuetext", text);
  s.slider.disabled = s.steps.length <= 1;
}

/**
 * Draw the two accept buttons and the reason they are off.
 * @param {Object} s - the state of the bar.
 */
function paintActions(s) {
  const { accept, batch, tally, batchCount } = s;
  accept.textContent = t("ui.maskreview.accept_all");
  accept.disabled = tally.acceptable === 0;
  accept.title = tally.acceptable === 0 ? t("ui.maskreview.accept_all.none") : "";
  accept.setAttribute("aria-disabled", String(tally.acceptable === 0));
  batch.textContent = t("ui.maskbatch.button");
  batch.disabled = batchCount === 0;
  batch.title = batchCount === 0 ? t("ui.maskreview.accept_all.none") : "";
  batch.setAttribute("aria-disabled", String(batchCount === 0));
  s.why.textContent = (tally.total > 0 && accept.disabled) || batch.disabled ? t("ui.maskreview.accept_all.none") : "";
  s.why.hidden = s.why.textContent === "";
}

/**
 * Draw the bar again.
 * @param {Object} s - the state of the bar.
 */
function paint(s) {
  const { tally, scored } = s;
  s.note.hidden = scored || tally.total === 0;
  s.note.textContent = t("ui.maskreview.no_scores");
  const text = t("ui.maskreview.threshold.count", { count: tally.total, shown: formatNumber(tally.shown), total: formatNumber(tally.total) });
  paintLine(s, text);
  const hidden = scored && tally.total > 0 && tally.shown === 0;
  s.count.textContent = hidden ? t("ui.maskreview.threshold.hidden", { count: tally.total }) : text;
  s.more.textContent = t("ui.maskreview.threshold.more");
  s.more.hidden = !hidden;
  paintActions(s);
  s.element.hidden = tally.total === 0 && s.batchCount === 0;
  s.actions.hidden = s.element.hidden;
  s.element.classList.toggle("is-batch-only", tally.total === 0);
  s.ask.hidden = !s.asking;
}

/**
 * Close the question of "Accept Likely in this image".
 * @param {Object} s - the state of the bar.
 * @param {boolean} yes - the person accepted.
 */
function answer(s, yes) {
  s.asking = false;
  paint(s);
  if (yes) {
    s.onAcceptAll();
  } else {
    s.accept.focus();
  }
}

/**
 * Open the question of "Accept Likely in this image" (nothing is sent until the person accepts).
 * @param {Object} s - the state of the bar.
 */
function askAcceptAll(s) {
  if (s.tally.acceptable === 0) {
    return;
  }
  s.asking = true;
  const yes = el("button", { type: "button", class: "btn btn-primary btn-sm", text: t("ui.review.accept"), onclick: () => answer(s, true) });
  const no = el("button", { type: "button", class: "btn btn-secondary btn-sm", text: t("ui.close"), onclick: () => answer(s, false) });
  s.ask.replaceChildren(el("p", { class: "threshold-ask-text", text: t("ui.maskreview.accept_all.ask", { count: s.tally.acceptable }) }), el("span", { class: "answer-buttons" }, yes, no));
  paint(s);
  yes.focus();
}

/**
 * Close the question with Escape.
 * @param {Object} s - the state of the bar.
 * @param {KeyboardEvent} event - the key.
 */
function onAskKey(s, event) {
  if (event.key === "Escape") {
    event.stopPropagation();
    answer(s, false);
  }
}

/**
 * Put the accept buttons back in the foot of the bar.
 * @param {Object} s - the state of the bar.
 */
function dock(s) {
  if (s.actions.parentElement !== s.foot) {
    s.foot.append(s.actions);
  }
}

/**
 * Take the cutoffs of the scope (the slider keeps the place the person left it, as far as the new steps reach).
 * @param {Object} s - the state of the bar.
 * @param {number[]} thresholds - the cutoffs, ascending from 0, placed by rank of the scores of the scope.
 */
function setSteps(s, thresholds) {
  s.steps = thresholds.length > 0 ? [...thresholds] : [0];
  s.scopeSteps = true;
  const saved = Number(readSetting(s.key, "0"));
  s.place = Math.max(0, Math.min(s.steps.length - 1, Number.isFinite(saved) ? saved : 0));
  paint(s);
}

/**
 * Take the number of Likely masks and regions the scope has (the batch dialog needs at least one).
 * @param {Object} s - the state of the bar.
 * @param {number} count - the Likely suggestions pending review in the scope.
 */
function setBatch(s, count) {
  s.batchCount = count;
  paint(s);
}

/**
 * Say whether the version that suggested gives real scores: the slider and the levels show only when it does.
 * @param {Object} s - the state of the bar.
 * @param {boolean} on - `provides_scores` of the version.
 */
function setScored(s, on) {
  if (s.scored !== on) {
    s.scored = on;
    paint(s);
  }
}

/**
 * Take the scores of the suggestions of the image on screen: they are the steps of the slider (the lowest step
 * shows every suggestion) until the scope gives its cutoffs (`setSteps`). The place is kept while the scores stay
 * the same.
 * @param {Object} s - the state of the bar.
 * @param {number[]} scores - the scores, ascending.
 */
function setScores(s, scores) {
  const joined = scores.join(",");
  if (s.scopeSteps || joined === s.seen) {
    return;
  }
  s.seen = joined;
  s.steps = [0, ...new Set(scores)];
  s.place = 0;
  paint(s);
}

/**
 * Take the counts of the suggestions of the image on screen.
 * @param {Object} s - the state of the bar.
 * @param {{shown: number, total: number, acceptable: number}} next - the counts.
 */
function setTally(s, next) {
  s.tally = next;
  if (s.tally.acceptable === 0) {
    s.asking = false;
  }
  paint(s);
}

/**
 * Move the slider one step when the version gives scores.
 * @param {Object} s - the state of the bar.
 * @param {number} direction - 1 shows fewer suggestions, -1 more.
 */
function step(s, direction) {
  if (s.scored) {
    move(s, s.place - direction);
  }
}

/**
 * Create the bar.
 * @param {Object} options - how it works.
 * @param {string} options.projectId - the project (the levels shown are kept per project).
 * @param {Function} options.onChange - called with the score from which suggestions are shown when the slider moves.
 * @param {Function} options.onAcceptAll - called when the person confirms "Accept Likely in this image".
 * @param {Function} options.onBatch - called when the person opens "Accept the likely...".
 * @param {Function} options.onLevels - called with the Set of levels to show when the person toggles one.
 * @returns {Object} the bar, with the same face as `createBoxThreshold`: `element`, `actions`, `dock()`, `setSteps`,
 *   `setBatch`, `setTally`, `value()`, `levels()`, `step(direction)`, `askAcceptAll()`, `asking()` and `refresh()`, plus
 *   `setScored(on)` and `setScores(scores)` (the steps of the image on screen, used until the scope gives its own).
 */
export function createMaskThreshold({ projectId, onChange, onAcceptAll, onBatch, onLevels }) {
  const s = createState({ projectId, onChange, onAcceptAll, onBatch, onLevels });
  s.ask.addEventListener("keydown", (event) => onAskKey(s, event));
  paint(s);
  return {
    element: s.element,
    actions: s.actions,
    dock: () => dock(s),
    setSteps: (thresholds) => setSteps(s, thresholds),
    setBatch: (count) => setBatch(s, count),
    setScored: (on) => setScored(s, on),
    setScores: (scores) => setScores(s, scores),
    setTally: (next) => setTally(s, next),
    value: () => (s.scored ? s.steps[s.place] : 0),
    levels: () => (s.scored ? new Set(s.shownLevels) : new Set(LEVELS)),
    step: (direction) => step(s, direction),
    askAcceptAll: () => askAcceptAll(s),
    asking: () => s.asking,
    refresh: () => paint(s),
  };
}
