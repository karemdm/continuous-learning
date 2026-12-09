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
function noLikelyText(likely) {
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
 * Build the state of the bar: the options, the cutoffs, the counts and the elements.
 * @param {Object} options - how it works (see `createBoxThreshold`).
 * @returns {Object} the state.
 */
function createState(options) {
  const { projectId } = options;
  const levelsKey = `box_levels_${projectId}`;
  const saved = readSetting(levelsKey, BOX_LEVELS.join(",")).split(",").filter((level) => BOX_LEVELS.includes(level));
  // ready: false until the first cutoffs arrive (the count is a skeleton and the slider waits)
  // reserved: the image on screen had suggestions and all are answered, so the bar keeps its place
  // likely: the calibration of Likely of the version that suggests, when known
  const s = { ...options, key: `box_threshold_${projectId}`, levelsKey, steps: [0], place: 0, tally: { shown: 0, total: 0, acceptable: 0 }, asking: false, ready: false, batchBoxes: 0, reserved: false, likely: null };
  s.shownLevels = new Set(saved.length > 0 ? saved : BOX_LEVELS);
  s.levelButtons = new Map(BOX_LEVELS.map((level) => [level, el("button", { type: "button", class: "btn btn-secondary btn-sm threshold-level", onclick: () => toggle(s, level) }, el("span", { "aria-hidden": "true" }, icon(LEVEL_ICONS[level])), el("span", { class: "threshold-level-word" }))]));
  s.toggles = el("div", { class: "threshold-levels", role: "group" }, ...s.levelButtons.values());
  s.few = el("span", { class: "threshold-end" });
  s.many = el("span", { class: "threshold-end" });
  s.slider = el("input", { type: "range", class: "threshold-range", min: "0", max: "0", step: "1", value: "0", oninput: () => move(s, s.steps.length - 1 - Number(s.slider.value)) });
  s.count = el("span", { class: "threshold-count", role: "status", "aria-live": "polite" });
  s.more = el("button", { type: "button", class: "btn btn-link btn-sm", onclick: () => showMore(s) });
  s.accept = el("button", { type: "button", class: "btn btn-secondary btn-sm threshold-accept", onclick: () => askAcceptAll(s) });
  s.batch = el("button", { type: "button", class: "btn btn-secondary btn-sm threshold-batch", onclick: () => s.onBatch() });
  s.why = el("span", { class: "threshold-why muted", id: "threshold-why", hidden: true });  // the reason the buttons are off, in view (a title is not seen on touch)
  s.accept.setAttribute("aria-describedby", s.why.id);
  s.batch.setAttribute("aria-describedby", s.why.id);
  s.ask = el("div", { class: "threshold-ask", role: "group", hidden: true });
  s.actions = el("span", { class: "threshold-actions" }, s.accept, s.batch);
  s.foot = el("div", { class: "threshold-foot" }, s.count, s.more, s.why, s.actions);
  s.element = el(
    "div",
    { class: "box-threshold", role: "group", hidden: true },
    el("div", { class: "threshold-line" }, s.few, s.slider, s.many, s.toggles),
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
  writeSetting(s.key, String(s.place));
  paint(s);
  s.onChange(s.steps[s.place]);
}

/**
 * "Show more": every level on and the slider at "Many and risky".
 * @param {Object} s - the state of the bar.
 */
function showMore(s) {
  if (s.shownLevels.size < BOX_LEVELS.length) {
    s.shownLevels = new Set(BOX_LEVELS);
    writeSetting(s.levelsKey, BOX_LEVELS.join(","));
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
  writeSetting(s.levelsKey, BOX_LEVELS.filter((item) => next.has(item)).join(","));
  paint(s);
  s.onLevels(new Set(next));
}

/**
 * Draw the level toggles and the two ends of the slider.
 * @param {Object} s - the state of the bar.
 */
function paintLevels(s) {
  s.toggles.setAttribute("aria-label", t("ui.boxreview.levels"));
  for (const [level, button] of s.levelButtons) {
    button.setAttribute("aria-pressed", String(s.shownLevels.has(level)));
    button.setAttribute("aria-label", levelText(level));
    button.title = levelText(level);
    button.lastChild.textContent = levelText(level);
  }
  s.few.textContent = t("ui.boxreview.threshold.few");
  s.many.textContent = t("ui.boxreview.threshold.many");
}

/**
 * Draw the two buttons of acceptance and the reason they are off.
 * @param {Object} s - the state of the bar.
 * @param {boolean} answered - every suggestion of the image on screen is answered.
 */
function paintButtons(s, answered) {
  const { accept, batch, why, tally, likely } = s;
  accept.textContent = t("ui.boxreview.accept_all");
  accept.disabled = tally.acceptable === 0;
  accept.title = tally.acceptable === 0 ? noLikelyText(likely) : "";
  accept.setAttribute("aria-disabled", String(tally.acceptable === 0));
  batch.textContent = t("ui.boxbatch.button");
  batch.disabled = s.batchBoxes === 0;
  batch.title = s.batchBoxes === 0 ? noLikelyText(likely) : "";
  batch.setAttribute("aria-disabled", String(s.batchBoxes === 0));
  why.textContent = !answered && ((tally.total > 0 && accept.disabled) || batch.disabled) ? noLikelyText(likely) : "";
  why.hidden = why.textContent === "";
  why.classList.toggle("is-reason", Boolean(likely) && likely.status !== "calibrated");
}

/**
 * Draw the count, the slider and the button again.
 * @param {Object} s - the state of the bar.
 */
function paint(s) {
  const { slider, tally, element } = s;
  paintLevels(s);
  // the slider runs from few (left) to many (right), so its left end is the highest cutoff
  slider.max = String(s.steps.length - 1);
  slider.value = String(s.steps.length - 1 - s.place);
  slider.setAttribute("aria-label", t("ui.boxreview.threshold.label"));
  const text = t("ui.boxreview.threshold.count", { count: tally.total, shown: formatNumber(tally.shown), total: formatNumber(tally.total) });
  slider.setAttribute("aria-valuetext", text);
  const hidden = tally.total > 0 && tally.shown === 0;
  const answered = s.reserved && tally.total === 0 && s.batchBoxes === 0;
  s.count.textContent = !s.ready ? "" : answered ? t("ui.boxreview.threshold.answered") : hidden ? t("ui.boxreview.threshold.hidden", { count: tally.total }) : text;
  s.count.classList.toggle("is-skeleton", !s.ready);
  slider.classList.toggle("is-waiting", !s.ready);
  s.more.textContent = t("ui.boxreview.threshold.more");
  s.more.hidden = !hidden;
  paintButtons(s, answered);
  element.hidden = tally.total === 0 && s.batchBoxes === 0 && !s.reserved;
  s.actions.hidden = element.hidden;
  element.classList.toggle("is-batch-only", tally.total === 0 && !answered);
  element.classList.toggle("is-answered", answered);
  s.ask.hidden = !s.asking;
  slider.disabled = s.steps.length <= 1;
}

/**
 * Close the question of "Accept Likely in this image".
 * @param {Object} s - the state of the bar.
 * @param {boolean} [focus] - put the focus back on the button.
 */
function closeAsk(s, focus = false) {
  s.asking = false;
  paint(s);
  if (focus) {
    s.accept.focus();
  }
}

/**
 * Accept the Likely boxes of the image: close the question and tell the screen.
 * @param {Object} s - the state of the bar.
 */
function acceptAll(s) {
  closeAsk(s);
  s.onAcceptAll();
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
  const yes = el("button", { type: "button", class: "btn btn-primary btn-sm", text: t("ui.review.accept"), onclick: () => acceptAll(s) });
  const no = el("button", { type: "button", class: "btn btn-secondary btn-sm", text: t("ui.close"), onclick: () => closeAsk(s, true) });
  s.ask.replaceChildren(el("p", { class: "threshold-ask-text", text: t("ui.boxreview.accept_all.ask", { count: s.tally.acceptable }) }), el("span", { class: "answer-buttons" }, yes, no));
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
 * Bring the two buttons of acceptance back to the bar (the strip of the image has no room for them).
 * @param {Object} s - the state of the bar.
 */
function dock(s) {
  if (s.actions.parentElement !== s.foot) {
    s.foot.append(s.actions);
  }
}

/**
 * Take the cutoffs of the project (the slider keeps the place the person left it, as far as the new steps reach).
 * @param {Object} s - the state of the bar.
 * @param {number[]} thresholds - the cutoffs, ascending from 0.
 */
function setSteps(s, thresholds) {
  s.steps = thresholds.length > 0 ? [...thresholds] : [0];
  s.ready = true;
  const saved = Number(readSetting(s.key, "0"));
  s.place = Math.max(0, Math.min(s.steps.length - 1, Number.isFinite(saved) ? saved : 0));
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
  if (next.acceptable === 0) {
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
 * @param {Function} options.onAcceptAll - called when the person confirms "Accept Likely in this image".
 * @param {Function} options.onBatch - called when the person opens "Accept the likely...".
 * @param {Function} options.onLevels - called with the Set of levels to show when the person toggles one.
 * @returns {Object} the bar: `element`, `actions` (the two buttons of acceptance, which the screen may put in the strip
 *   of the image; `dock()` brings them back under the slider), `setSteps(thresholds)`, `setTally(tally)`, `value()`,
 *   `step(direction)` (1 for more boxes, -1 for fewer: the keys `[` and `]`), `setBatch(count, likely)`, `reserve(on)`
 *   (keep the room of the bar while every suggestion of the image is answered), `levels()`, `askAcceptAll()`,
 *   `asking()` and `refresh()` (texts again).
 */
export function createBoxThreshold(options) {
  const s = createState(options);
  s.slider.addEventListener("keydown", (event) => onSliderKey(s, event));
  s.ask.addEventListener("keydown", (event) => onAskKey(s, event));
  paint(s);
  return {
    element: s.element,
    actions: s.actions,
    dock: () => dock(s),
    setSteps: (thresholds) => setSteps(s, thresholds),
    setBatch: (count, calibration = null) => setBatch(s, count, calibration),
    setTally: (next) => setTally(s, next),
    value: () => s.steps[s.place],
    reserve: (on) => reserve(s, on),
    levels: () => new Set(s.shownLevels),
    step: (direction) => move(s, s.place - direction),
    askAcceptAll: () => askAcceptAll(s),
    asking: () => s.asking,
    refresh: () => paint(s),
  };
}
