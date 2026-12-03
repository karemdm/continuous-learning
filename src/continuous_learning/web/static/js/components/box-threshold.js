/**
 * The bar of the review of suggested boxes (docs/UX.md 4.1, design of issue #212): the slider that decides which
 * suggestions are shown, the live count and "Accept all in this image".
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
 * "Accept all in this image" (Shift+A) asks once ("Accept the 3 boxes as they are? They stay as reviewed but are not
 * used as examples.") and is disabled, with its reason, while no Likely box is shown.
 * @module components/box-threshold
 */

import { el } from "../shell/dom.js";
import { formatNumber } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { readSetting, writeSetting } from "../shell/store.js";

/**
 * Create the bar.
 * @param {Object} options - how it works.
 * @param {string} options.projectId - the project (the place of the slider is kept per project).
 * @param {Function} options.onChange - called with the score from which suggestions are shown when the person moves
 *   the slider.
 * @param {Function} options.onAcceptAll - called when the person confirms "Accept all in this image".
 * @param {Function} options.onBatch - called when the person opens "Accept the likely...".
 * @returns {Object} the bar: `element`, `setSteps(thresholds)`, `setTally(tally)`, `value()`, `step(direction)`,
 *   `setBatch(count)`, `askAcceptAll()`, `visible(on)` and `refresh()` (texts again).
 */
export function createBoxThreshold({ projectId, onChange, onAcceptAll, onBatch }) {
  const key = `box_threshold_${projectId}`;
  let steps = [0];
  let place = 0;
  let tally = { shown: 0, total: 0, acceptable: 0 };
  let asking = false;
  let batchBoxes = 0;
  const few = el("span", { class: "threshold-end" });
  const many = el("span", { class: "threshold-end" });
  const slider = el("input", { type: "range", class: "threshold-range", min: "0", max: "0", step: "1", value: "0", oninput: () => move(steps.length - 1 - Number(slider.value)) });
  const count = el("span", { class: "threshold-count", role: "status", "aria-live": "polite" });
  const more = el("button", { type: "button", class: "btn btn-link btn-sm", onclick: () => move(0) });
  const accept = el("button", { type: "button", class: "btn btn-secondary btn-sm threshold-accept", onclick: () => askAcceptAll() });
  const batch = el("button", { type: "button", class: "btn btn-secondary btn-sm threshold-batch", onclick: () => onBatch() });
  const ask = el("div", { class: "threshold-ask", role: "group", hidden: true });
  const element = el(
    "div",
    { class: "box-threshold", role: "group", hidden: true },
    el("div", { class: "threshold-line" }, few, slider, many),
    el("div", { class: "threshold-foot" }, count, more, accept, batch),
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
   * Draw the count, the slider and the button again.
   */
  function paint() {
    few.textContent = t("ui.boxreview.threshold.few");
    many.textContent = t("ui.boxreview.threshold.many");
    // the slider runs from few (left) to many (right), so its left end is the highest cutoff
    slider.max = String(steps.length - 1);
    slider.value = String(steps.length - 1 - place);
    slider.setAttribute("aria-label", t("ui.boxreview.threshold.label"));
    const text = t("ui.boxreview.threshold.count", { shown: formatNumber(tally.shown), total: formatNumber(tally.total) });
    slider.setAttribute("aria-valuetext", text);
    const hidden = tally.total > 0 && tally.shown === 0;
    count.textContent = hidden ? t("ui.boxreview.threshold.hidden", { count: formatNumber(tally.total) }) : text;
    more.textContent = t("ui.boxreview.threshold.more");
    more.hidden = !hidden;
    accept.textContent = t("ui.boxreview.accept_all");
    accept.disabled = tally.acceptable === 0;
    accept.title = tally.acceptable === 0 ? t("ui.boxreview.accept_all.none") : "";
    accept.setAttribute("aria-disabled", String(tally.acceptable === 0));
    batch.textContent = t("ui.boxbatch.button");
    batch.disabled = batchBoxes === 0;
    batch.title = batchBoxes === 0 ? t("ui.boxreview.accept_all.none") : "";
    batch.setAttribute("aria-disabled", String(batchBoxes === 0));
    element.hidden = tally.total === 0 && batchBoxes === 0;
    element.classList.toggle("is-batch-only", tally.total === 0);
    ask.hidden = !asking;
    slider.disabled = steps.length <= 1;
  }

  /**
   * Open the question of "Accept all in this image" (nothing is sent until the person accepts).
   */
  function askAcceptAll() {
    if (tally.acceptable === 0) {
      return;
    }
    asking = true;
    const yes = el("button", { type: "button", class: "btn btn-primary btn-sm", text: t("ui.review.accept"), onclick: () => { asking = false; paint(); onAcceptAll(); } });
    const no = el("button", { type: "button", class: "btn btn-secondary btn-sm", text: t("ui.close"), onclick: () => { asking = false; paint(); accept.focus(); } });
    ask.replaceChildren(el("p", { class: "threshold-ask-text", text: t("ui.boxreview.accept_all.ask", { count: formatNumber(tally.acceptable) }) }), el("span", { class: "answer-buttons" }, yes, no));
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
    /**
     * Take the cutoffs of the project (the slider keeps the place the person left it, as far as the new steps reach).
     * @param {number[]} thresholds - the cutoffs, ascending from 0.
     */
    setSteps(thresholds) {
      steps = thresholds.length > 0 ? [...thresholds] : [0];
      const saved = Number(readSetting(key, "0"));
      place = Math.max(0, Math.min(steps.length - 1, Number.isFinite(saved) ? saved : 0));
      paint();
    },
    /**
     * Take the number of Likely boxes the scope has (the batch dialog needs at least one).
     * @param {number} count - the Likely suggested boxes pending review in the scope.
     */
    setBatch(count) {
      batchBoxes = count;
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
