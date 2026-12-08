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
  const key = `mask_threshold_${projectId}`;
  const levelsKey = `mask_levels_${projectId}`;
  const saved = readSetting(levelsKey, LEVELS.join(",")).split(",").filter((level) => LEVELS.includes(level));
  let shownLevels = new Set(saved.length > 0 ? saved : LEVELS);
  let steps = [0];
  let place = 0;
  let tally = { shown: 0, total: 0, acceptable: 0 };
  let scored = false;
  let asking = false;
  let seen = "";
  let scopeSteps = false;  // true once the scope gave its cutoffs: the scores of the image no longer set the steps
  let batchCount = 0;
  const levelButtons = new Map(LEVELS.map((level) => [level, el("button", { type: "button", class: "btn btn-secondary btn-sm threshold-level", onclick: () => toggle(level) }, el("span", { "aria-hidden": "true" }, icon(LEVEL_ICONS[level])), el("span", { class: "threshold-level-word" }))]));
  const toggles = el("div", { class: "threshold-levels", role: "group" }, ...levelButtons.values());
  const few = el("span", { class: "threshold-end" });
  const many = el("span", { class: "threshold-end" });
  const slider = el("input", { type: "range", class: "threshold-range", min: "0", max: "0", step: "1", value: "0", oninput: () => move(steps.length - 1 - Number(slider.value)) });
  const line = el("div", { class: "threshold-line" }, few, slider, many, toggles);
  const count = el("span", { class: "threshold-count", role: "status", "aria-live": "polite" });
  const more = el("button", { type: "button", class: "btn btn-link btn-sm", onclick: () => showMore() });
  const accept = el("button", { type: "button", class: "btn btn-secondary btn-sm threshold-accept", onclick: () => askAcceptAll() });
  const batch = el("button", { type: "button", class: "btn btn-secondary btn-sm threshold-batch", onclick: () => onBatch() });
  const why = el("span", { class: "threshold-why muted", id: "threshold-why", hidden: true });
  accept.setAttribute("aria-describedby", why.id);
  batch.setAttribute("aria-describedby", why.id);
  const note = el("p", { class: "threshold-note muted", hidden: true });
  const ask = el("div", { class: "threshold-ask", role: "group", hidden: true });
  const actions = el("span", { class: "threshold-actions" }, accept, batch);
  const foot = el("div", { class: "threshold-foot" }, count, more, why, actions);
  const element = el("div", { class: "box-threshold mask-threshold", role: "group", hidden: true }, line, note, foot, ask);

  /**
   * Move the slider to a place and tell the screen.
   * @param {number} next - the index of the cutoff: 0 shows every suggestion, the last only the best ones.
   */
  function move(next) {
    place = Math.max(0, Math.min(steps.length - 1, next));
    if (scopeSteps) {
      writeSetting(key, String(place));
    }
    paint();
    onChange(steps[place]);
  }

  /**
   * "Show more": every level on and the slider at the lowest cutoff.
   */
  function showMore() {
    if (shownLevels.size < LEVELS.length) {
      shownLevels = new Set(LEVELS);
      writeSetting(levelsKey, LEVELS.join(","));
      onLevels(new Set(shownLevels));
    }
    move(0);
  }

  /**
   * Turn a level on or off (at least one stays on) and tell the screen.
   * @param {string} level - `likely` or `uncertain`.
   */
  function toggle(level) {
    const next = new Set(shownLevels);
    if (next.has(level)) {
      next.delete(level);
    } else {
      next.add(level);
    }
    if (next.size === 0) {
      return;
    }
    shownLevels = next;
    writeSetting(levelsKey, LEVELS.filter((item) => next.has(item)).join(","));
    paint();
    onLevels(new Set(next));
  }

  /**
   * Draw the bar again.
   */
  function paint() {
    line.hidden = !scored;
    note.hidden = scored || tally.total === 0;
    note.textContent = t("ui.maskreview.no_scores");
    toggles.setAttribute("aria-label", t("ui.maskreview.levels"));
    for (const [level, button] of levelButtons) {
      button.setAttribute("aria-pressed", String(shownLevels.has(level)));
      button.setAttribute("aria-label", levelText(level));
      button.title = levelText(level);
      button.lastChild.textContent = levelText(level);
    }
    few.textContent = t("ui.maskreview.threshold.few");
    many.textContent = t("ui.maskreview.threshold.many");
    slider.max = String(steps.length - 1);
    slider.value = String(steps.length - 1 - place);
    slider.setAttribute("aria-label", t("ui.maskreview.threshold.label"));
    const text = t("ui.maskreview.threshold.count", { count: tally.total, shown: formatNumber(tally.shown), total: formatNumber(tally.total) });
    slider.setAttribute("aria-valuetext", text);
    const hidden = scored && tally.total > 0 && tally.shown === 0;
    count.textContent = hidden ? t("ui.maskreview.threshold.hidden", { count: tally.total }) : text;
    more.textContent = t("ui.maskreview.threshold.more");
    more.hidden = !hidden;
    accept.textContent = t("ui.maskreview.accept_all");
    accept.disabled = tally.acceptable === 0;
    accept.title = tally.acceptable === 0 ? t("ui.maskreview.accept_all.none") : "";
    accept.setAttribute("aria-disabled", String(tally.acceptable === 0));
    batch.textContent = t("ui.maskbatch.button");
    batch.disabled = batchCount === 0;
    batch.title = batchCount === 0 ? t("ui.maskreview.accept_all.none") : "";
    batch.setAttribute("aria-disabled", String(batchCount === 0));
    why.textContent = (tally.total > 0 && accept.disabled) || batch.disabled ? t("ui.maskreview.accept_all.none") : "";
    why.hidden = why.textContent === "";
    element.hidden = tally.total === 0 && batchCount === 0;
    actions.hidden = element.hidden;
    element.classList.toggle("is-batch-only", tally.total === 0);
    ask.hidden = !asking;
    slider.disabled = steps.length <= 1;
  }

  /**
   * Open the question of "Accept Likely in this image" (nothing is sent until the person accepts).
   */
  function askAcceptAll() {
    if (tally.acceptable === 0) {
      return;
    }
    asking = true;
    const yes = el("button", { type: "button", class: "btn btn-primary btn-sm", text: t("ui.review.accept"), onclick: () => { asking = false; paint(); onAcceptAll(); } });
    const no = el("button", { type: "button", class: "btn btn-secondary btn-sm", text: t("ui.close"), onclick: () => { asking = false; paint(); accept.focus(); } });
    ask.replaceChildren(el("p", { class: "threshold-ask-text", text: t("ui.maskreview.accept_all.ask", { count: tally.acceptable }) }), el("span", { class: "answer-buttons" }, yes, no));
    paint();
    yes.focus();
  }

  ask.addEventListener("keydown", (event) => {
    if (event.key === "Escape") {
      event.stopPropagation();
      asking = false;
      paint();
      accept.focus();
    }
  });
  paint();
  return {
    element,
    actions,
    dock() {
      if (actions.parentElement !== foot) {
        foot.append(actions);
      }
    },
    /**
     * Take the cutoffs of the scope (the slider keeps the place the person left it, as far as the new steps reach).
     * @param {number[]} thresholds - the cutoffs, ascending from 0, placed by rank of the scores of the scope.
     */
    setSteps(thresholds) {
      steps = thresholds.length > 0 ? [...thresholds] : [0];
      scopeSteps = true;
      const saved = Number(readSetting(key, "0"));
      place = Math.max(0, Math.min(steps.length - 1, Number.isFinite(saved) ? saved : 0));
      paint();
    },
    /**
     * Take the number of Likely masks and regions the scope has (the batch dialog needs at least one).
     * @param {number} count - the Likely suggestions pending review in the scope.
     */
    setBatch(count) {
      batchCount = count;
      paint();
    },
    /**
     * Say whether the version that suggested gives real scores: the slider and the levels show only when it does.
     * @param {boolean} on - `provides_scores` of the version.
     */
    setScored(on) {
      if (scored !== on) {
        scored = on;
        paint();
      }
    },
    /**
     * Take the scores of the suggestions of the image on screen: they are the steps of the slider (the lowest step
     * shows every suggestion) until the scope gives its cutoffs (`setSteps`). The place is kept while the scores stay
     * the same.
     * @param {number[]} scores - the scores, ascending.
     */
    setScores(scores) {
      const joined = scores.join(",");
      if (scopeSteps || joined === seen) {
        return;
      }
      seen = joined;
      steps = [0, ...new Set(scores)];
      place = 0;
      paint();
    },
    setTally(next) {
      tally = next;
      if (tally.acceptable === 0) {
        asking = false;
      }
      paint();
    },
    value: () => (scored ? steps[place] : 0),
    levels: () => (scored ? new Set(shownLevels) : new Set(LEVELS)),
    step(direction) {
      if (scored) {
        move(place - direction);
      }
    },
    askAcceptAll,
    asking: () => asking,
    refresh: paint,
  };
}
