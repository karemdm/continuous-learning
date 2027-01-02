/**
 * The bar of the review of suggested masks and regions: the slider that decides which suggestions of the image are
 * shown, the live count, "Accept all Likely (whole task)…" and "Accept all above 0,25…".
 *
 * The slider is there only when the version that suggested gives real scores (`provides_scores`):
 * their steps are the cutoffs the server places by rank of the scores of the whole scope (`thresholds` of
 * `GET .../suggestions/summary`, as for boxes), so each step adds a similar number of suggestions and the place is kept
 * per project; until the scope answers they are the scores of the suggestions of the image on screen. Beside the
 * slider the score of the step is written as a decimal of the language (0,25 / 0.25), and the person can type one,
 * between two steps too; a mark shows where Likely starts (`review/score-cutoff.js`). For hard
 * masks every suggestion is Uncertain, so the bar leaves them out and says so. The slider only hides: nothing stored
 * changes. `[` and `]` move it one step. Shift+A accepts every suggestion of the image the slider shows, whatever its
 * level, after one question (no button: Mark complete accepts the Likely ones too) and does nothing while none is shown. "Accept all Likely (whole task)…" (job,
 * task or project, as the scope bar says) opens the batch dialog (`box-batch.js`) for the whole scope; it sits at the
 * end of the bar, and while the scope has no Likely suggestion it is not there and one short line says why (the whole
 * reason behind the "?" beside it). "Accept
 * all above 0,25…", a link after it, opens the same dialog for every suggestion of the scope with a score of at least
 * the one of the slider, Uncertain ones too (they stay `accepted_batch`, never examples).
 * @module components/shapes/mask-threshold
 */

import { el } from "../../shell/dom.js";
import { formatNumber } from "../../shell/format.js";
import { t } from "../../shell/i18n.js";
import { batchText, buildEnds, buildInfo, paintEnds, paintWhy, returnFocus } from "../review/review-levels.js";
import { buildCutoff, cutoffOf, paintCutoff, restoreCutoff, saveCutoff, setCutoffInfo, stepBelow } from "../review/score-cutoff.js";

/** The levels a suggested mask can have. */
const LEVELS = ["likely", "uncertain"];

/**
 * Build the state of the bar: the options, the steps, the tally and the elements.
 * @param {Object} options - how it works (see `createMaskThreshold`).
 * @returns {Object} the state.
 */
function createState(options) {
  const s = { ...options, key: `mask_threshold_${options.projectId}`, steps: [0], place: 0, tally: { shown: 0, total: 0, acceptable: 0 }, scored: false, source: null, asking: false, seen: "", scopeSteps: false, batchCount: 0, reserved: false, likely: null, askFrom: null, model: null };
  // scopeSteps: true once the scope gave its cutoffs, the scores of the image no longer set the steps
  buildEnds(s);
  s.slider = el("input", { type: "range", class: "threshold-range", min: "0", max: "0", step: "1", value: "0", oninput: () => move(s, s.steps.length - 1 - Number(s.slider.value)) });
  buildCutoff(s, () => typed(s));
  s.line = el("div", { class: "threshold-line" }, s.few, s.track, s.many, s.cutoff);
  s.count = el("span", { class: "threshold-count", role: "status", "aria-live": "polite" });
  s.more = el("button", { type: "button", class: "btn btn-link btn-sm", onclick: () => showMore(s) });
  s.batch = el("button", { type: "button", class: "btn btn-secondary btn-sm threshold-batch", onclick: () => s.onBatch() });
  s.why = el("span", { class: "threshold-why muted", hidden: true });
  s.note = el("p", { class: "threshold-note muted", hidden: true });
  s.ask = el("div", { class: "threshold-ask", role: "group", hidden: true });
  s.actions = el("span", { class: "threshold-actions" }, s.batch, s.above);
  buildInfo(s);
  s.foot = el("div", { class: "threshold-foot" }, s.count, s.more, s.why, s.info, s.actions);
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
  s.typed = null;
  typed(s);
}

/**
 * Keep the place of the slider and show the suggestions from the score of the bar (typed or of the step).
 * @param {Object} s - the state of the bar.
 */
function typed(s) {
  if (s.scopeSteps) {
    saveCutoff(s);
  }
  paint(s);
  s.onChange(cutoffOf(s));
}

/**
 * "Show more": the slider at the lowest cutoff.
 * @param {Object} s - the state of the bar.
 */
function showMore(s) {
  move(s, 0);
}

/**
 * Draw the slider line: the two ends and the slider.
 * @param {Object} s - the state of the bar.
 * @param {string} text - the count of the slider, for screen readers.
 */
function paintLine(s, text) {
  s.line.hidden = !s.scored;
  paintEnds(s, { few: "ui.maskreview.threshold.few", many: "ui.maskreview.threshold.many" });
  s.slider.max = String(s.steps.length - 1);
  s.slider.value = String(s.steps.length - 1 - s.place);
  s.slider.setAttribute("aria-label", t("ui.maskreview.threshold.label"));
  s.slider.setAttribute("aria-valuetext", text);
  s.slider.disabled = s.steps.length <= 1;
}

/**
 * Say why no Likely suggestion can be accepted: the version cannot call a mask Likely yet (and what is missing), or the
 * scope simply has none left.
 * @param {?{status: string, more_images: ?number, images_left: ?number, wrong_too_often: ?boolean}} likely - the calibration of the version that suggests.
 * @returns {string} the text.
 */
export function noLikelyMaskText(likely) {
  if (!likely || likely.status === "calibrated") {
    return t("ui.maskreview.accept_all.none");
  }
  const more = likely.more_images;
  if (Number.isInteger(more) && more > 0) {
    const left = likely.images_left;
    return Number.isInteger(left) && more > left ? t("ui.maskreview.likely.beyond") : t("ui.maskreview.likely.more", { count: more });
  }
  // too few to calibrate, but the best ones are wrong too often: more of the same images would not help
  const few = likely.status === "too_few_examples" && !likely.wrong_too_often;
  return t(few ? "ui.maskreview.likely.too_few" : "ui.maskreview.likely.unreachable");
}

/**
 * Draw "Accept all Likely (whole task)…", or in its place the reason no Likely suggestion can be accepted.
 * @param {Object} s - the state of the bar.
 * @param {boolean} answered - every suggestion of the image on screen is answered (its own line says so).
 */
function paintActions(s, answered) {
  const { batch, tally, batchCount, likely } = s;
  batch.textContent = batchText(s.scope());
  batch.hidden = batchCount === 0;
  const text = !answered && ((tally.total > 0 && tally.acceptable === 0) || batch.hidden) ? noLikelyMaskText(likely) : "";
  paintWhy(s, text, Boolean(likely) && likely.status !== "calibrated", "ui.maskreview.likely.none");
  s.info.hidden = s.reason.hidden;  // the "?" holds the whole reason only
}

/**
 * Draw the bar again.
 * @param {Object} s - the state of the bar.
 */
function paint(s) {
  const { tally, scored } = s;
  const notes = [s.source === null ? "" : t("ui.maskreview.source", { model: s.source }), scored ? "" : t("ui.maskreview.no_scores")];
  s.note.textContent = notes.filter(Boolean).join(" ");
  s.note.hidden = s.note.textContent === "" || tally.total === 0;
  const text = t("ui.maskreview.threshold.count", { count: tally.total, shown: formatNumber(tally.shown), total: formatNumber(tally.total) });
  paintLine(s, text);
  const hidden = scored && tally.total > 0 && tally.shown === 0;
  const answered = s.reserved && tally.total === 0 && s.batchCount === 0;
  const done = answered && s.isComplete() ? "ui.maskreview.threshold.answered_done" : "ui.maskreview.threshold.answered";
  s.count.textContent = answered ? t(done) : hidden ? t("ui.maskreview.threshold.hidden", { count: tally.total }) : text;
  s.more.textContent = t("ui.maskreview.threshold.more");
  s.more.hidden = !hidden;
  paintActions(s, answered);
  paintCutoff(s, scored);
  s.element.hidden = tally.total === 0 && s.batchCount === 0 && !s.reserved;
  s.actions.hidden = s.element.hidden;
  s.element.classList.toggle("is-batch-only", tally.total === 0 && !answered);
  s.element.classList.toggle("is-answered", answered);
  s.ask.hidden = !s.asking;
}

/**
 * Close the question of Shift+A (accept the suggestions of the image that are shown).
 * @param {Object} s - the state of the bar.
 * @param {boolean} yes - the person accepted.
 */
function answer(s, yes) {
  s.asking = false;
  paint(s);
  if (yes) {
    s.onAcceptAll();
  } else {
    returnFocus(s);
  }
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
  const yes = el("button", { type: "button", class: "btn btn-primary btn-sm", text: t("ui.review.accept"), onclick: () => answer(s, true) });
  const no = el("button", { type: "button", class: "btn btn-secondary btn-sm", text: t("ui.close"), onclick: () => answer(s, false) });
  s.ask.replaceChildren(el("p", { class: "threshold-ask-text", text: t("ui.maskreview.accept_all.ask", { count: s.tally.shown }) }), el("span", { class: "answer-buttons" }, yes, no));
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
 * Take the cutoffs of the scope (the slider keeps the place and the typed score the person left, as far as the new
 * steps reach).
 * @param {Object} s - the state of the bar.
 * @param {number[]} thresholds - the cutoffs, ascending from 0, placed by rank of the scores of the scope.
 * @param {?number} model - the version that suggests (the place and the typed score are kept per version).
 */
function setSteps(s, thresholds, model) {
  s.steps = thresholds.length > 0 ? [...thresholds] : [0];
  s.model = model;
  s.scopeSteps = true;
  restoreCutoff(s);
  paint(s);
}

/**
 * Take the number of Likely masks and regions the scope has (the batch dialog needs at least one).
 * @param {Object} s - the state of the bar.
 * @param {number} count - the Likely suggestions pending review in the scope.
 * @param {?{status: string, more_images: ?number}} [calibration] - whether the version that suggests can call a mask
 *   Likely (`likely` of `GET .../suggestions/summary`): when it cannot, the reason replaces "No Likely suggestion to accept".
 */
function setBatch(s, count, calibration = null) {
  s.batchCount = count;
  s.likely = calibration;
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
 * Name the version the suggestions of the image on screen come from, when it is not the one of the header.
 * @param {Object} s - the state of the bar.
 * @param {number|null} model - the version, or null when it is the one of the header.
 */
function setSource(s, model) {
  if (s.source !== model) {
    s.source = model;
    paint(s);
  }
}

/**
 * Take the scores of the suggestions of the image on screen: rounded down to a hundredth (`stepBelow`), they are the
 * steps of the slider (the lowest step shows every suggestion) until the scope gives its cutoffs (`setSteps`). The place is kept while the scores stay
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
  s.steps = [0, ...new Set(scores.map((score) => stepBelow(score)))];
  s.place = 0;
  s.typed = null;
  paint(s);
}

/**
 * Take the counts of the suggestions of the image on screen.
 * @param {Object} s - the state of the bar.
 * @param {{shown: number, total: number, acceptable: number}} next - the counts.
 */
function setTally(s, next) {
  s.tally = next;
  if (s.tally.shown === 0) {
    s.asking = false;
  }
  paint(s);
}

/**
 * Keep the bar in its place, with one line that says every suggestion is answered, while the image on screen has none
 * left to answer.
 * @param {Object} s - the state of the bar.
 * @param {boolean} on - true while the image on screen had suggestions and all of them were answered.
 */
function reserve(s, on) {
  s.reserved = on;
}

/**
 * Move the slider one step when the version gives scores.
 * @param {Object} s - the state of the bar.
 * @param {number} direction - -1 shows fewer suggestions (a higher cutoff), 1 more.
 */
function step(s, direction) {
  if (s.scored) {
    move(s, s.place - direction);
  }
}

/**
 * Create the bar.
 * @param {Object} options - how it works.
 * @param {string} options.projectId - the project (the place of the slider is kept per project).
 * @param {Function} options.onChange - called with the score from which suggestions are shown when the slider moves.
 * @param {Function} options.onAcceptAll - called when the person confirms the suggestions of the image that are shown (Shift+A).
 * @param {Function} options.onBatch - called when the person opens "Accept all Likely (whole task)…".
 * @param {Function} options.onAbove - called with the score of the bar when the person opens "Accept all above 0,25…".
 * @param {Function} [options.isComplete] - tells whether the image on screen is marked complete.
 * @param {Function} [options.scope] - gives the task and job of the scope bar (null: the whole project).
 * @returns {Object} the bar, with the same face as `createBoxThreshold`: `element`, `setSteps`,
 *   `setBatch(count, likely)`, `setTally`, `value()`, `levels()`, `step(direction)`, `askAcceptAll()`, `asking()` and `refresh()`, plus
 *   `setScored(on)`, `setSource(model)` (the version of the suggestions of the image, when not the one of the header)
 *   `setScores(scores)` (the steps of the image on screen, used until the scope gives its own) and
 *   `setCutoffInfo({count, likelyFrom})` (the suggestions of the scope and where Likely starts).
 */
export function createMaskThreshold({ projectId, onChange, onAcceptAll, onBatch, onAbove, isComplete = () => false, scope = () => null }) {
  const s = createState({ projectId, onChange, onAcceptAll, onBatch, onAbove, isComplete, scope });
  s.ask.addEventListener("keydown", (event) => onAskKey(s, event));
  paint(s);
  return {
    element: s.element,
    setSteps: (thresholds, model = null) => setSteps(s, thresholds, model),
    setBatch: (count, likely) => setBatch(s, count, likely),
    setScored: (on) => setScored(s, on),
    setSource: (model) => setSource(s, model),
    setScores: (scores) => setScores(s, scores),
    setTally: (next) => setTally(s, next),
    reserve: (on) => reserve(s, on),
    value: () => (s.scored ? cutoffOf(s) : 0),
    levels: () => new Set(LEVELS),
    step: (direction) => step(s, direction),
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
