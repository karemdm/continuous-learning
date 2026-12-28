/**
 * The "Threshold" card of Evaluate for the anomaly type: choose the threshold by what it should catch, "catch at
 * least N% of the defect images" or "flag at most N% of the Normal images", previewed on the images kept to measure
 * from the scores the version kept (no model runs). "Use this threshold" keeps the goal with the version: the next
 * version sets its own threshold to meet it on its own images kept to measure. The version shown keeps its answers
 * and no version becomes current. Below the floor of the measure the card says "Not enough data".
 * @module components/evaluate-threshold
 */

import { api, errorText } from "../shell/api.js";
import { el } from "../shell/dom.js";
import { formatNumber, formatPercent } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { measureStatus } from "../shell/measure.js";
import { showToast } from "../shell/toast.js";
import { shareRange } from "./evaluate-anomaly.js";
import { drawRoc } from "./evaluate-roc.js";

/** Each goal: the share asked for at first, the range the field takes in percent, and its words. */
export const GOALS = {
  defects: { start: 90, min: 1, max: 100, pick: "ui.threshold.pick.defects", label: "ui.threshold.field.defects", before: "ui.threshold.field.defects_before", after: "ui.threshold.field.defects_after", goal: "ui.threshold.goal.defects" },
  false_alarms: { start: 10, min: 0, max: 99, pick: "ui.threshold.pick.false_alarms", label: "ui.threshold.field.false_alarms", before: "ui.threshold.field.false_alarms_before", after: "ui.threshold.field.false_alarms_after", goal: "ui.threshold.goal.false_alarms" },
};

/**
 * Read the percent typed in the target field.
 * @param {string} typed - what the field holds.
 * @param {string} goal - `defects` or `false_alarms`.
 * @returns {number|null} the percent, or null when it is not a number in the range of the goal.
 */
export function readPercent(typed, goal) {
  const value = Number(String(typed).replace(",", "."));
  const range = GOALS[goal];
  return String(typed).trim() !== "" && Number.isFinite(value) && value >= range.min && value <= range.max ? Math.round(value * 10) / 10 : null;
}

/**
 * Write what a threshold catches.
 * @param {{defects_found: Object, normal_flagged: Object}} found - the shares at a threshold.
 * @returns {Object<string, string>} the parameters of the sentences.
 */
function catchParams(found) {
  const defects = found.defects_found;
  const normal = found.normal_flagged;
  return { found: formatNumber(defects.hits), defects: formatNumber(defects.n), found_range: shareRange(defects), flagged: formatNumber(normal.hits), normal: formatNumber(normal.n), flagged_range: shareRange(normal) };
}

/**
 * Write a goal in words.
 * @param {{goal: string, target: number}} goal - the goal and its share from 0 to 1.
 * @returns {string} for example "catch at least 90% of the defect images".
 */
function goalText(goal) {
  return t(GOALS[goal.goal].goal, { percent: formatPercent(goal.target) });
}

/**
 * Write the line of the threshold a version used when a goal was chosen before it was made.
 * @param {number} model - the version.
 * @param {Object} used - `threshold_level` of its card (`source`, `goal`, `target`, `model`).
 * @param {number} floor - the images kept to measure each side needs.
 * @returns {string} the sentence.
 */
export function usedText(model, used, floor) {
  const params = { model, from: used.model, goal: goalText(used), floor: formatNumber(floor) };
  return t(used.source === "target" ? "ui.threshold.used_target" : "ui.threshold.used_own", params);
}

/**
 * Draw the button of a goal in the switch.
 * @param {Object} s - the state of the card.
 * @param {string} goal - `defects` or `false_alarms`.
 * @returns {HTMLElement} the button; choosing it starts the goal at its first share.
 */
function goalButton(s, goal) {
  return el("button", { type: "button", "aria-pressed": String(s.goal === goal), text: t(GOALS[goal].pick), onclick: () => pickGoal(s, goal) });
}

/**
 * Switch to a goal at its first share.
 * @param {Object} s - the state of the card.
 * @param {string} goal - `defects` or `false_alarms`.
 */
function pickGoal(s, goal) {
  s.goal = goal;
  s.percent = GOALS[goal].start;
  load(s);
}

/**
 * Draw the goal switch, the field, the preview and the button that keeps the goal.
 * @param {Object} s - the state of the card.
 * @param {Object} found - `GET .../threshold` with `preview`.
 * @returns {HTMLElement} the block.
 */
function drawGoal(s, found) {
  const range = GOALS[s.goal];
  const toggle = el("div", { class: "segmented", role: "group", "aria-label": t("ui.threshold.pick.label") }, goalButton(s, "defects"), goalButton(s, "false_alarms"));
  const input = el("input", { class: "input likely-target-input", id: "threshold-target", type: "number", inputmode: "decimal", min: String(range.min), max: String(range.max), step: "1", value: String(s.percent), "aria-describedby": "threshold-answer threshold-error" });
  const error = el("p", { class: "field-error", id: "threshold-error", role: "alert" });
  input.addEventListener("change", () => {
    const percent = readPercent(input.value, s.goal);
    error.textContent = percent === null ? t("ui.threshold.invalid", { min: range.min, max: range.max }) : "";
    if (percent !== null) {
      s.percent = percent;
      load(s);
    }
  });
  const field = el("div", { class: "field likely-field" }, el("label", { class: "field-label", for: "threshold-target", text: t(range.label) }), el("div", { class: "likely-target-row" }, el("span", { "aria-hidden": "true", text: t(range.before) }), input, el("span", { "aria-hidden": "true", text: t(range.after) })), error);
  const answer = el("p", { id: "threshold-answer", role: "status", text: t("ui.threshold.preview", catchParams(found.preview)) });
  const use = el("button", { type: "button", class: "btn btn-primary", "aria-describedby": "threshold-use-help", text: t("ui.threshold.use"), onclick: () => choose(s) });
  const help = el("p", { class: "muted field-help", id: "threshold-use-help", text: t("ui.threshold.use_help", { model: s.card.number }) });
  return el("div", { class: "likely-target" }, toggle, field, answer, el("div", { class: "likely-actions" }, use, help));
}

/**
 * Draw the line of the goal kept with the version, with the way to forget it.
 * @param {Object} s - the state of the card.
 * @returns {HTMLElement|null} the line, or null without a choice.
 */
function drawChosen(s) {
  const choice = s.card?.threshold_choice;
  if (!choice) {
    return null;
  }
  const text = t("ui.threshold.chosen", { model: s.card.number, goal: goalText(choice), ...catchParams(choice) });
  const back = el("button", { type: "button", class: "btn btn-link btn-sm", text: t("ui.threshold.forget"), onclick: () => forget(s) });
  return el("div", { class: "likely-chosen", role: "note" }, el("p", { text }), back);
}

/**
 * Draw the card for an answer.
 * @param {Object} s - the state of the card.
 * @param {Object} found - `GET .../threshold`.
 * @returns {Array<HTMLElement>} what goes in the body.
 */
function drawThreshold(s, found) {
  const used = s.card?.threshold_level ? el("p", { class: "muted", role: "note", text: usedText(s.card.number, s.card.threshold_level, found.floor) }) : null;
  if (found.status !== "measured") {
    const short = t("ui.threshold.not_enough", { floor: formatNumber(found.floor), abnormal: formatNumber(found.abnormal), normal: formatNumber(found.normal) });
    return [used, el("p", { class: "notice-inline", role: "status", text: short })].filter(Boolean);
  }
  const now = found.current ? el("p", { class: "likely-now-line", text: t("ui.threshold.now", catchParams(found.current)) }) : null;
  const measured = el("p", { class: "muted", text: t("ui.threshold.measured", { count: found.n, shown: formatNumber(found.n) }) });
  const curve = found.roc ? drawRoc(found.roc, [{ label: t("ui.threshold.roc_now"), at: found.current }, { label: t("ui.threshold.roc_preview"), at: found.preview }]) : null;
  return [now, used, drawChosen(s), drawGoal(s, found), curve, measured].filter(Boolean);
}

/**
 * Read and draw the preview of the version, goal and share chosen; an answer is kept, so going back is instant.
 * @param {Object} s - the state of the card.
 */
async function load(s) {
  if (!s.card) {
    return;
  }
  if (measureStatus(s.card.measure ?? { status: "none" }) === "none") {
    s.body.replaceChildren(el("p", { class: "muted", text: t("ui.threshold.not_measured") }));
    return;
  }
  const key = `${s.card.number}:${s.goal}:${s.percent}`;
  const token = ++s.token;
  try {
    const found = s.cache.get(key) ?? await api(`${s.base}/models/${s.card.number}/threshold?goal=${s.goal}&target=${s.percent / 100}`, { quiet: true });
    s.cache.set(key, found);
    if (token === s.token) {
      const focused = document.activeElement?.id;
      s.body.replaceChildren(...drawThreshold(s, found));
      if (focused === "threshold-target") {
        s.body.querySelector("#threshold-target")?.focus();  // the field keeps the focus while the answer changes
      }
    }
  } catch (error) {
    if (token === s.token) {
      const text = error?.params?.reason === "answers_not_kept" ? t("ui.threshold.not_kept") : errorText(error);
      s.body.replaceChildren(el("p", { class: "notice-inline", role: "status", text }));
    }
  }
}

/**
 * Keep the goal with the version (nothing else happens).
 * @param {Object} s - the state of the card.
 */
async function choose(s) {
  try {
    const answer = await api(`${s.base}/models/${s.card.number}/threshold`, { method: "PUT", quiet: true, body: { goal: s.goal, target: s.percent / 100 } });
    s.card.threshold_choice = answer.threshold_choice;
    showToast(t("ui.threshold.kept", { model: s.card.number }), { kind: "success" });
    load(s);
  } catch (error) {
    showToast(errorText(error), { kind: "error" });
  }
}

/**
 * Forget the goal kept with the version.
 * @param {Object} s - the state of the card.
 */
async function forget(s) {
  try {
    await api(`${s.base}/models/${s.card.number}/threshold`, { method: "DELETE", quiet: true });
    delete s.card.threshold_choice;
    showToast(t("ui.threshold.forgotten", { model: s.card.number }), { kind: "success" });
    load(s);
  } catch (error) {
    showToast(errorText(error), { kind: "error" });
  }
}

/**
 * Create the card; it draws nothing until `showThreshold` names a version.
 * @param {string} base - the address of the type in the API.
 * @returns {Object} the state: `element` is the section.
 */
export function createThreshold(base) {
  const s = { base, card: null, goal: "defects", percent: GOALS.defects.start, cache: new Map(), token: 0 };
  s.body = el("div", { class: "likely-body", "aria-live": "polite" });
  const head = el("div", { class: "eval-head" }, el("div", {}, el("h2", { id: "evaluate-threshold-title", text: t("ui.threshold.title") }), el("p", { class: "muted", text: t("ui.threshold.intro") })));
  s.element = el("section", { class: "models-section evaluate-threshold", "aria-labelledby": "evaluate-threshold-title" }, head, s.body);
  return s;
}

/**
 * Show the card of a version.
 * @param {Object} s - the state of the card.
 * @param {Object} card - the version card.
 */
export function showThreshold(s, card) {
  s.card = card;
  load(s);
}
