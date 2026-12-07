/**
 * The bar of the review of suggested boxes (docs/UX.md 4.1, design of issue #212): the slider that decides which
 * suggestions are shown, the live count and "Accept Likely in this image".
 *
 * The slider goes from "Few and sure" (only the boxes with the highest scores) to "Many and risky" (every
 * suggestion). Its steps are the cutoffs the server places by rank of the scores of the project (`thresholds` of
 * `GET .../suggestions/summary`), so each step adds a similar number of boxes; the number of the score is never
 * shown. It only hides: nothing stored changes. The place is kept per project in the browser. `[` and `]` move it one
 * step. When it hides every box of the image the count says so with "Show more".
 *
 * "Accept the likely..." opens the batch dialog (`box-batch.js`) for the whole scope; the bar also shows when the
 * image on screen has no suggestion but the scope still has Likely boxes.
 *
 * "Accept Likely in this image" (Shift+A) asks once ("Accept the 3 boxes as they are? They stay as reviewed but are not
 * used as examples.") and is disabled, with its reason, while no Likely box is shown.
 * @module components/box-threshold
 */

import { el } from "../shell/dom.js";
import { formatNumber } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { icon } from "../shell/icons.js";
import { readSetting, writeSetting } from "../shell/store.js";
import { LEVEL_ICONS, levelText } from "./provenance-chip.js";

/** The levels a suggested box can have, and the order of their toggles. */
const BOX_LEVELS = ["likely", "uncertain"];

/**
 * Say why no Likely box can be accepted: the version cannot call a box Likely yet (and what is missing), or the
 * scope simply has none left.
 * @param {?{status: string, more_images: ?number, images_left: ?number}} likely - the calibration of the version that suggests.
 * @returns {string} the text.
 */
export function noLikelyText(likely) {
  if (!likely || likely.status === "calibrated") {
    return t("ui.boxreview.accept_all.none");
  }
  const more = likely.more_images;
  const left = likely.images_left;
  if (Number.isInteger(more) && more > 0) {
    if (Number.isInteger(left) && more > left) {
      return t("ui.boxreview.likely.beyond");
    }
    return t("ui.boxreview.likely.more", { count: more });
  }
  return t(likely.status === "too_few_examples" ? "ui.boxreview.likely.too_few" : "ui.boxreview.likely.unreachable");
}

/**
 * Create the bar.
 * @param {Object} options - how it works.
 * @param {string} options.projectId - the project (the place of the slider is kept per project).
 * @param {Function} options.onChange - called with the score from which suggestions are shown when the person moves
 *   the slider.
 * @param {Function} options.onAcceptAll - called when the person confirms "Accept Likely in this image".
 * @param {Function} options.onBatch - called when the person opens "Accept the likely...".
 * @param {Function} options.onLevels - called with the Set of levels to show when the person toggles one.
 * @returns {Object} the bar: `element`, `actions` (the two buttons of acceptance, which the screen may put in the strip
 *   of the image; `dock()` brings them back under the slider), `setSteps(thresholds)`, `setTally(tally)`, `value()`, `step(direction)`,
 *   `setBatch(count, likely)`, `reserve(on)`, `askAcceptAll()`, `visible(on)` and `refresh()` (texts again).
 */
export function createBoxThreshold({ projectId, onChange, onAcceptAll, onBatch, onLevels }) {
  const key = `box_threshold_${projectId}`;
  let steps = [0];
  let place = 0;
  let tally = { shown: 0, total: 0, acceptable: 0 };
  let asking = false;
  let ready = false;  // false until the first cutoffs arrive: the count is a skeleton and the slider waits
  let batchBoxes = 0;
  let reserved = false;  // the image on screen had suggestions and all are answered: the bar keeps its place
  let likely = null;  // the calibration of Likely of the version that suggests, when known
  const levelsKey = `box_levels_${projectId}`;
  const saved = readSetting(levelsKey, BOX_LEVELS.join(",")).split(",").filter((level) => BOX_LEVELS.includes(level));
  let shownLevels = new Set(saved.length > 0 ? saved : BOX_LEVELS);
  const levelButtons = new Map(BOX_LEVELS.map((level) => [level, el("button", { type: "button", class: "btn btn-secondary btn-sm threshold-level", onclick: () => toggle(level) }, el("span", { "aria-hidden": "true" }, icon(LEVEL_ICONS[level])), el("span", { class: "threshold-level-word" }))]));
  const toggles = el("div", { class: "threshold-levels", role: "group" }, ...levelButtons.values());
  const few = el("span", { class: "threshold-end" });
  const many = el("span", { class: "threshold-end" });
  const slider = el("input", { type: "range", class: "threshold-range", min: "0", max: "0", step: "1", value: "0", oninput: () => move(steps.length - 1 - Number(slider.value)) });
  const count = el("span", { class: "threshold-count", role: "status", "aria-live": "polite" });
  const more = el("button", { type: "button", class: "btn btn-link btn-sm", onclick: () => showMore() });
  const accept = el("button", { type: "button", class: "btn btn-secondary btn-sm threshold-accept", onclick: () => askAcceptAll() });
  const batch = el("button", { type: "button", class: "btn btn-secondary btn-sm threshold-batch", onclick: () => onBatch() });
  const why = el("span", { class: "threshold-why muted", id: "threshold-why", hidden: true });  // the reason the buttons are off, in view (a title is not seen on touch)
  accept.setAttribute("aria-describedby", why.id);
  batch.setAttribute("aria-describedby", why.id);
  const ask = el("div", { class: "threshold-ask", role: "group", hidden: true });
  const actions = el("span", { class: "threshold-actions" }, accept, batch);
  const foot = el("div", { class: "threshold-foot" }, count, more, why, actions);
  const element = el(
    "div",
    { class: "box-threshold", role: "group", hidden: true },
    el("div", { class: "threshold-line" }, few, slider, many, toggles),
    foot,
    ask,
  );

  /**
   * Move the slider to a place and tell the screen.
   * @param {number} next - the index of the cutoff: 0 is the lowest (every box, "Many and risky"), the last is the
   *   highest ("Few and sure").
   */
  function move(next) {
    place = Math.max(0, Math.min(steps.length - 1, next));
    writeSetting(key, String(place));
    paint();
    onChange(steps[place]);
  }

  /**
   * "Show more": every level on and the slider at "Many and risky".
   */
  function showMore() {
    if (shownLevels.size < BOX_LEVELS.length) {
      shownLevels = new Set(BOX_LEVELS);
      writeSetting(levelsKey, BOX_LEVELS.join(","));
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
    writeSetting(levelsKey, BOX_LEVELS.filter((item) => next.has(item)).join(","));
    paint();
    onLevels(new Set(next));
  }

  /**
   * Draw the count, the slider and the button again.
   */
  function paint() {
    toggles.setAttribute("aria-label", t("ui.boxreview.levels"));
    for (const [level, button] of levelButtons) {
      button.setAttribute("aria-pressed", String(shownLevels.has(level)));
      button.setAttribute("aria-label", levelText(level));
      button.title = levelText(level);
      button.lastChild.textContent = levelText(level);
    }
    few.textContent = t("ui.boxreview.threshold.few");
    many.textContent = t("ui.boxreview.threshold.many");
    // the slider runs from few (left) to many (right), so its left end is the highest cutoff
    slider.max = String(steps.length - 1);
    slider.value = String(steps.length - 1 - place);
    slider.setAttribute("aria-label", t("ui.boxreview.threshold.label"));
    const text = t("ui.boxreview.threshold.count", { count: tally.total, shown: formatNumber(tally.shown), total: formatNumber(tally.total) });
    slider.setAttribute("aria-valuetext", text);
    const hidden = tally.total > 0 && tally.shown === 0;
    const answered = reserved && tally.total === 0 && batchBoxes === 0;
    count.textContent = !ready ? "" : answered ? t("ui.boxreview.threshold.answered") : hidden ? t("ui.boxreview.threshold.hidden", { count: tally.total }) : text;
    count.classList.toggle("is-skeleton", !ready);
    slider.classList.toggle("is-waiting", !ready);
    more.textContent = t("ui.boxreview.threshold.more");
    more.hidden = !hidden;
    accept.textContent = t("ui.boxreview.accept_all");
    accept.disabled = tally.acceptable === 0;
    accept.title = tally.acceptable === 0 ? noLikelyText(likely) : "";
    accept.setAttribute("aria-disabled", String(tally.acceptable === 0));
    batch.textContent = t("ui.boxbatch.button");
    batch.disabled = batchBoxes === 0;
    batch.title = batchBoxes === 0 ? noLikelyText(likely) : "";
    batch.setAttribute("aria-disabled", String(batchBoxes === 0));
    why.textContent = !answered && ((tally.total > 0 && accept.disabled) || batch.disabled) ? noLikelyText(likely) : "";
    why.hidden = why.textContent === "";
    why.classList.toggle("is-reason", Boolean(likely) && likely.status !== "calibrated");
    element.hidden = tally.total === 0 && batchBoxes === 0 && !reserved;
    actions.hidden = element.hidden;
    element.classList.toggle("is-batch-only", tally.total === 0 && !answered);
    element.classList.toggle("is-answered", answered);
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
    ask.replaceChildren(el("p", { class: "threshold-ask-text", text: t("ui.boxreview.accept_all.ask", { count: tally.acceptable }) }), el("span", { class: "answer-buttons" }, yes, no));
    paint();
    yes.focus();
  }

  slider.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && asking) {
      asking = false;
      paint();
    }
  });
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
    /**
     * Bring the two buttons of acceptance back to the bar (the strip of the image has no room for them).
     */
    dock() {
      if (actions.parentElement !== foot) {
        foot.append(actions);
      }
    },
    /**
     * Take the cutoffs of the project (the slider keeps the place the person left it, as far as the new steps reach).
     * @param {number[]} thresholds - the cutoffs, ascending from 0.
     */
    setSteps(thresholds) {
      steps = thresholds.length > 0 ? [...thresholds] : [0];
      ready = true;
      const saved = Number(readSetting(key, "0"));
      place = Math.max(0, Math.min(steps.length - 1, Number.isFinite(saved) ? saved : 0));
      paint();
    },
    /**
     * Take the number of Likely boxes the scope has (the batch dialog needs at least one).
     * @param {number} count - the Likely suggested boxes pending review in the scope.
     * @param {?{status: string, more_images: ?number}} [calibration] - whether the version that suggests can call
     *   a box Likely (`likely` of `GET .../suggestions/summary`): when it cannot, the reason replaces "No Likely
     *   boxes to accept".
     */
    setBatch(count, calibration = null) {
      batchBoxes = count;
      likely = calibration;
      ready = true;
      paint();
    },
    /**
     * Show how many suggestions the image has and how many the slider shows.
     * @param {{shown: number, total: number, acceptable: number}} next - the counts of the image on screen.
     */
    setTally(next) {
      tally = next;
      if (tally.acceptable === 0) {
        asking = false;
      }
      paint();
    },
    value: () => steps[place],
    /**
     * Keep the bar in its place, with one line that says every suggestion is answered, while the image on screen
     * has none left to answer (the image would grow into the room of the bar otherwise).
     * @param {boolean} on - true while the image on screen had suggestions and all of them were answered.
     */
    reserve(on) {
      reserved = on;
    },
    /**
     * Give the levels the toggles show.
     * @returns {Set<string>} `likely` and `uncertain`, or one of them.
     */
    levels: () => new Set(shownLevels),

    /**
     * Move the slider one step (the keys `[` and `]`).
     * @param {number} direction - 1 for more boxes, -1 for fewer.
     */
    step(direction) {
      move(place - direction);
    },
    askAcceptAll,
    /**
     * Tell whether the question of "Accept all" is open.
     * @returns {boolean} true while it is open.
     */
    asking: () => asking,
    refresh: paint,
  };
}
