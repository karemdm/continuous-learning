/**
 * The bar of the review of suggested boxes (docs/UX.md 4.1): the slider that decides which
 * suggestions are shown, the live count, "Accept all Likely (whole task)…" and "Accept all above 0,25…".
 *
 * The slider goes from "Few and sure" (only the boxes with the highest scores) to "Many and risky" (every
 * suggestion). Its steps are the cutoffs the server places by rank of the scores of the project (`thresholds` of
 * `GET .../suggestions/summary`), so each step adds a similar number of boxes. Beside it the score of the model of
 * the step is written as a decimal of the language (0,25 / 0.25), and the person can type one, between two steps
 * too; a mark on the slider shows where Likely starts (`likely_from`). It only hides: nothing stored changes. The
 * place is kept per project in the browser. `[` and `]` move it one step. When it hides every box of the image the
 * count says so with "Show more".
 *
 * "Accept all Likely (whole task)…" (job, task or project, as the scope bar says) opens the batch dialog
 * (`box-batch.js`) for the whole scope; it stays the main action. "Accept all above 0,25…", a link after it, opens
 * the same dialog for every box of the scope with a score of at least the one of the slider, Uncertain ones too
 * (they stay `accepted_batch`, never examples; `review/score-cutoff.js`). It sits at the end of the bar, never in the strip of the selected box, so it is
 * not read as a second Accept; while the scope has no Likely box it is not there and one short line says why (the
 * whole reason, and what Mark complete does, are behind the "?" at the end of the bar). The bar also shows when the image on screen has no suggestion but the scope still has Likely boxes.
 *
 * Shift+A accepts every box of the image the slider shows, whatever its level, after one question ("Accept the 3
 * boxes as they are? They stay as reviewed but are not used as examples."), so the slider decides which ones; it has
 * no button, since Mark complete accepts the Likely rest too.
 * @module components/boxes/box-threshold
 */

import { el } from "../../shell/dom.js";
import { formatNumber } from "../../shell/format.js";
import { t } from "../../shell/i18n.js";
import { batchText, buildEnds, buildInfo, paintEnds, paintWhy, returnFocus } from "../review/review-levels.js";
import { buildCutoff, cutoffOf, paintCutoff, restoreCutoff, saveCutoff, setCutoffInfo } from "../review/score-cutoff.js";

/** The levels a suggested box can have. */
const BOX_LEVELS = ["likely", "uncertain"];

/**
 * Say why no Likely box can be accepted: the version cannot call a box Likely yet (and what is missing), the
 * suggestions were all found from a text, or the scope simply has none left.
 * @param {?{status: string, more_images: ?number, images_left: ?number, wrong_too_often: ?boolean}} likely - the calibration of the version that suggests.
 * @returns {string} the text.
 */
export function noLikelyText(likely) {
  if (!likely || likely.status === "calibrated") {
    return t("ui.boxreview.accept_all.none");
  }
  if (likely.status === "from_text") {
    return t("ui.boxreview.likely.from_text");  // no version made them: a box found from a text stays Uncertain
  }
  const more = likely.more_images;
  const left = likely.images_left;
  if (Number.isInteger(more) && more > 0) {
    if (Number.isInteger(left) && more > left) {
      return t("ui.boxreview.likely.beyond");
    }
    return t("ui.boxreview.likely.more", { count: more });
  }
  // too few to calibrate, but the best ones are wrong too often: more of the same images would not help
  const few = likely.status === "too_few_examples" && !likely.wrong_too_often;
  return t(few ? "ui.boxreview.likely.too_few" : "ui.boxreview.likely.unreachable");
}

/**
 * Build the state of the bar: the options, the cutoffs, the counts and the elements.
 * @param {Object} options - how it works (see `createBoxThreshold`).
 * @returns {Object} the state.
 */
function createState(options) {
  const { projectId } = options;
  // ready: false until the first cutoffs arrive (the count is a skeleton and the slider waits)
  // reserved: the image on screen had suggestions and all are answered, so the bar keeps its place
  // likely: the calibration of Likely of the version that suggests, when known
  const s = { isComplete: () => false, scope: () => null, ...options, key: `box_threshold_${projectId}`, steps: [0], place: 0, tally: { shown: 0, total: 0, acceptable: 0 }, asking: false, ready: false, batchBoxes: 0, reserved: false, likely: null, askFrom: null, model: null };
  buildEnds(s);
  s.slider = el("input", { type: "range", class: "threshold-range", min: "0", max: "0", step: "1", value: "0", oninput: () => move(s, s.steps.length - 1 - Number(s.slider.value)) });
  buildCutoff(s, () => typed(s));
  s.count = el("span", { class: "threshold-count", role: "status", "aria-live": "polite" });
  s.more = el("button", { type: "button", class: "btn btn-link btn-sm", onclick: () => showMore(s) });
  s.batch = el("button", { type: "button", class: "btn btn-secondary btn-sm threshold-batch", onclick: () => s.onBatch() });
  s.why = el("span", { class: "threshold-why muted", hidden: true });  // why no Likely box can be accepted, in view
  s.ask = el("div", { class: "threshold-ask", role: "group", hidden: true });
  s.actions = el("span", { class: "threshold-actions" }, s.batch, s.above);
  s.complete = el("p", { class: "threshold-complete" });  // what Mark complete does, as it is not one of the answers
  buildInfo(s, s.complete);
  s.foot = el("div", { class: "threshold-foot" }, s.count, s.more, s.why, s.info, s.actions);
  s.element = el(
    "div",
    { class: "box-threshold", role: "group", hidden: true },
    el("div", { class: "threshold-line" }, s.few, s.track, s.many, s.cutoff),
    s.foot,
    s.ask,
  );
  return s;
}

/**
 * Move the slider to a place and tell the screen.
 * @param {Object} s - the state of the bar.
 * @param {number} next - the index of the cutoff: 0 is the lowest (every box, "Many and risky"), the last is the
 *   highest ("Few and sure").
 */
function move(s, next) {
  s.place = Math.max(0, Math.min(s.steps.length - 1, next));
  s.typed = null;
  typed(s);
}

/**
 * Keep the place of the slider and show the suggestions from the score of the bar (typed or of the step).
 * @param {Object} s - the state of the bar.
 */
function typed(s) {
  saveCutoff(s);
  paint(s);
  s.onChange(cutoffOf(s));
}

/**
 * "Show more": the slider at "Many and risky".
 * @param {Object} s - the state of the bar.
 */
function showMore(s) {
  move(s, 0);
}

/**
 * Draw "Accept all Likely (whole task)…", or in its place the reason no Likely suggestion can be accepted.
 * @param {Object} s - the state of the bar.
 * @param {boolean} answered - every suggestion of the image on screen is answered.
 */
function paintButtons(s, answered) {
  const { batch, tally, likely } = s;
  batch.textContent = batchText(s.scope());
  batch.hidden = s.batchBoxes === 0;
  const text = !answered && ((tally.total > 0 && tally.acceptable === 0) || batch.hidden) ? noLikelyText(likely) : "";
  paintWhy(s, text, Boolean(likely) && likely.status !== "calibrated", "ui.boxreview.likely.none");
}

/**
 * Draw the count, the slider and the button again.
 * @param {Object} s - the state of the bar.
 */
function paint(s) {
  const { slider, tally, element } = s;
  paintEnds(s, { few: "ui.boxreview.threshold.few", many: "ui.boxreview.threshold.many" });
  // the slider runs from few (left) to many (right), so its left end is the highest cutoff
  slider.max = String(s.steps.length - 1);
  slider.value = String(s.steps.length - 1 - s.place);
  slider.setAttribute("aria-label", t("ui.boxreview.threshold.label"));
  slider.title = t("ui.boxreview.threshold.help");
  s.complete.textContent = t("ui.boxreview.threshold.complete_hint");
  const text = t("ui.boxreview.threshold.count", { count: tally.total, shown: formatNumber(tally.shown), total: formatNumber(tally.total) });
  slider.setAttribute("aria-valuetext", text);
  const hidden = tally.total > 0 && tally.shown === 0;
  const answered = s.reserved && tally.total === 0 && s.batchBoxes === 0;
  s.count.textContent = !s.ready ? "" : answered ? t(s.isComplete() ? "ui.boxreview.threshold.answered_done" : "ui.boxreview.threshold.answered") : hidden ? t("ui.boxreview.threshold.hidden", { count: tally.total }) : text;
  s.count.classList.toggle("is-skeleton", !s.ready);
  slider.classList.toggle("is-waiting", !s.ready);
  s.more.textContent = t("ui.boxreview.threshold.more");
  s.more.hidden = !hidden;
  paintButtons(s, answered);
  paintCutoff(s, s.ready);
  element.hidden = tally.total === 0 && s.batchBoxes === 0 && !s.reserved;
  s.actions.hidden = element.hidden;
  element.classList.toggle("is-batch-only", tally.total === 0 && !answered);
  element.classList.toggle("is-answered", answered);
  s.ask.hidden = !s.asking;
  slider.disabled = s.steps.length <= 1;
}

/**
 * Close the question of Shift+A (accept the boxes of the image that are shown).
 * @param {Object} s - the state of the bar.
 * @param {boolean} [focus] - put the focus back where it was when the question opened.
 */
function closeAsk(s, focus = false) {
  s.asking = false;
  paint(s);
  if (focus) {
    returnFocus(s);
  }
}

/**
 * Accept the boxes of the image that are shown: close the question and tell the screen.
 * @param {Object} s - the state of the bar.
 */
function acceptAll(s) {
  closeAsk(s);
  s.onAcceptAll();
}

/**
 * Open the question of Shift+A (nothing is sent until the person accepts).
 * @param {Object} s - the state of the bar.
 */
function askAcceptAll(s) {
  if (s.tally.shown === 0) {
    return;
  }
  s.asking = true;
  s.askFrom = document.activeElement;
  const yes = el("button", { type: "button", class: "btn btn-primary btn-sm", text: t("ui.review.accept"), onclick: () => acceptAll(s) });
  const no = el("button", { type: "button", class: "btn btn-secondary btn-sm", text: t("ui.close"), onclick: () => closeAsk(s, true) });
  s.ask.replaceChildren(el("p", { class: "threshold-ask-text", text: t("ui.boxreview.accept_all.ask", { count: s.tally.shown }) }), el("span", { class: "answer-buttons" }, yes, no));
  paint(s);
  yes.focus();
}

/**
 * Escape on the slider closes the open question.
 * @param {Object} s - the state of the bar.
 * @param {KeyboardEvent} event - the key.
 */
function onSliderKey(s, event) {
  if (event.key === "Escape" && s.asking) {
    closeAsk(s);
  }
}

/**
 * Escape in the question closes it (and only it) and gives the focus back to the button.
 * @param {Object} s - the state of the bar.
 * @param {KeyboardEvent} event - the key.
 */
function onAskKey(s, event) {
  if (event.key === "Escape") {
    event.stopPropagation();
    closeAsk(s, true);
  }
}

/**
 * Take the cutoffs of the project (the slider keeps the place and the typed score the person left, as far as the new
 * steps reach).
 * @param {Object} s - the state of the bar.
 * @param {number[]} thresholds - the cutoffs, ascending from 0.
 * @param {?number} model - the version that suggests (the place and the typed score are kept per version).
 */
function setSteps(s, thresholds, model) {
  s.steps = thresholds.length > 0 ? [...thresholds] : [0];
  s.model = model;
  s.ready = true;
  restoreCutoff(s);
  paint(s);
}

/**
 * Take the number of Likely boxes the scope has (the batch dialog needs at least one).
 * @param {Object} s - the state of the bar.
 * @param {number} count - the Likely suggested boxes pending review in the scope.
 * @param {?{status: string, more_images: ?number}} calibration - whether the version that suggests can call a box
 *   Likely (`likely` of `GET .../suggestions/summary`): when it cannot, the reason replaces "No Likely boxes to accept".
 */
function setBatch(s, count, calibration) {
  s.batchBoxes = count;
  s.likely = calibration;
  s.ready = true;
  paint(s);
}

/**
 * Show how many suggestions the image has and how many the slider shows.
 * @param {Object} s - the state of the bar.
 * @param {{shown: number, total: number, acceptable: number}} next - the counts of the image on screen.
 */
function setTally(s, next) {
  s.tally = next;
  if (next.shown === 0) {
    s.asking = false;
  }
  paint(s);
}

/**
 * Keep the bar in its place, with one line that says every suggestion is answered, while the image on screen has none
 * left to answer (the image would grow into the room of the bar otherwise).
 * @param {Object} s - the state of the bar.
 * @param {boolean} on - true while the image on screen had suggestions and all of them were answered.
 */
function reserve(s, on) {
  s.reserved = on;
}

/**
 * Create the bar.
 * @param {Object} options - how it works.
 * @param {string} options.projectId - the project (the place of the slider is kept per project).
 * @param {Function} options.onChange - called with the score from which suggestions are shown when the person moves
 *   the slider.
 * @param {Function} options.onAcceptAll - called when the person confirms the boxes of the image that are shown (Shift+A).
 * @param {Function} options.onBatch - called when the person opens "Accept all Likely (whole task)…".
 * @param {Function} options.onAbove - called with the score of the bar when the person opens "Accept all above 0,25…".
 * @param {Function} [options.scope] - gives the task and job of the scope bar (null: the whole project).
 * @param {Function} [options.isComplete] - tells whether the image on screen is marked complete.
 * @returns {Object} the bar: `element`, `setSteps(thresholds, model)`, `setTally(tally)`, `value()`,
 *   `step(direction)` (1 for more boxes, -1 for fewer: the keys `[` and `]`), `setBatch(count, likely)`, `reserve(on)`
 *   (keep the room of the bar while every suggestion of the image is answered), `levels()` (every level), `askAcceptAll()`,
 *   `asking()`, `refresh()` (texts again) and `setCutoffInfo({count, likelyFrom})` (the suggestions of the scope and
 *   where Likely starts).
 */
export function createBoxThreshold(options) {
  const s = createState(options);
  s.slider.addEventListener("keydown", (event) => onSliderKey(s, event));
  s.ask.addEventListener("keydown", (event) => onAskKey(s, event));
  paint(s);
  return {
    element: s.element,
    setSteps: (thresholds, model = null) => setSteps(s, thresholds, model),
    setBatch: (count, calibration = null) => setBatch(s, count, calibration),
    setTally: (next) => setTally(s, next),
    value: () => cutoffOf(s),
    reserve: (on) => reserve(s, on),
    levels: () => new Set(BOX_LEVELS),
    step: (direction) => move(s, s.place - direction),
    askAcceptAll: () => askAcceptAll(s),
    asking: () => s.asking,
    refresh: () => paint(s),
    setCutoffInfo: (info) => takeCutoffInfo(s, info),
  };
}

/**
 * Take the suggestions of the scope and where Likely starts, and draw the bar again.
 * @param {object} s - the state of the bar.
 * @param {{count: number|null, likelyFrom: number|null}} info - what the summary says.
 */
function takeCutoffInfo(s, info) {
  setCutoffInfo(s, info);
  paint(s);
}
