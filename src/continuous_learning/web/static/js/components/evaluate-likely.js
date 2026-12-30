/**
 * The "Likely level" card of Evaluate (classification and anomaly): how many images kept to measure the version
 * answers as Likely at each level and how many of those are right, from the answers it kept (no model runs). The
 * chart has the interval as a band and a marker for the level now, with a table of the same numbers. "I want 90%
 * right" gives the level that surely reaches it (the low end of its interval does) or says it is not reachable with
 * the images kept to measure. "Use this level for the next round" keeps that level as a target share right with the
 * version, shown in Train and Label review: the next version sorts its suggestions with the level that reaches it, or
 * keeps its own and says so here. It never makes a version current. Below the floor the card says "Not enough data"
 * and draws no curve; no curve either when no level answers enough images Likely. The sentence of the level now is left out when the measure of the version gives it already.
 * @module components/evaluate-likely
 */

import { api, errorText } from "../shell/api.js";
import { el } from "../shell/dom.js";
import { formatNumber } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { setDiffersText, waitingKey } from "../shell/measure.js";
import { showToast } from "../shell/toast.js";
import { ANOMALY, CLASSIFICATION } from "../shell/types.js";
import { drawLikelyChart } from "./likely-chart.js";
import { choiceText, coverText, latestChoice, percentDown, rightText, targetPercent, usedText } from "./likely-choice.js";
import { reserveLink } from "./reserve-link.js";

/** The share asked for at first, and the range the field takes, in percent. */
export const TARGET_DEFAULT = 90;  // the share the automatic Likely level aims at (`LIKELY_PRECISION`)
const TARGET_MIN = 50;
const TARGET_MAX = 99.9;

/** The reasons a curve cannot be drawn, each with its sentence. */
const REASONS = { answers_not_kept: "ui.likely.unavailable.answers", type: "ui.likely.unavailable.type", not_enough_data: "ui.likely.unavailable.short" };

/**
 * Read the share typed in the target field.
 * @param {string} typed - what the field holds, in percent.
 * @returns {number|null} the share from 0.5 to 0.999, or null when it is not a number in that range.
 */
export function readTarget(typed) {
  const value = Number(String(typed).replace(",", "."));
  return String(typed).trim() !== "" && Number.isFinite(value) && value >= TARGET_MIN && value <= TARGET_MAX ? Math.round(value * 10) / 1000 : null;
}

/**
 * Say why the curve could not be drawn.
 * @param {Object} error - the error of the call.
 * @returns {string} the sentence.
 */
export function likelyErrorText(error) {
  if (error?.code === "likely_level_not_on_curve") {
    return t("ui.likely.unavailable.level");  // the page sent a level of a curve drawn before
  }
  if (error?.code === "coverage_not_available") {
    return t(REASONS[error.params?.reason] ?? REASONS.type);
  }
  return errorText(error);
}

/**
 * Write what the level now gives.
 * @param {Object} found - the coverage answer.
 * @param {string} type - the annotation type.
 * @returns {string} the sentence.
 */
export function nowText(found, type) {
  const now = found.current;
  if (!now || now.n === 0) {
    return t(type === ANOMALY ? "ui.likely.now_none_anomaly" : "ui.likely.now_none");
  }
  if (!now.enough || !now.accuracy) {
    return t("ui.likely.now_short", { cover: coverText(now, found.n) });
  }
  return t(type === ANOMALY ? "ui.likely.now_anomaly" : "ui.likely.now", { cover: coverText(now, found.n), right: rightText(now.accuracy) });
}

/**
 * Find the level whose share right is surest: the row of the curve with the highest low end of its interval.
 * @param {Array<Object>} curve - the rows of the coverage curve (`accuracy` only on the rows with enough answers).
 * @returns {Object|null} the row, or null when no row has an accuracy.
 */
export function surestRow(curve) {
  return curve.filter((row) => row.accuracy).reduce((best, row) => (best === null || row.accuracy.low > best.accuracy.low ? row : best), null);
}

/**
 * Write the answer of the target field.
 * @param {Object} found - the coverage answer with `target`.
 * @returns {string} the sentence.
 */
export function targetText(found) {
  const asked = found.target;
  if (asked?.reason === "unreachable_apart" && asked.apart) {
    // a level reaches it only on the images that chose it: a version would keep its own level
    return t("ui.likely.unreachable_apart", { target: targetPercent(asked.target), cover: coverText(asked.apart, found.n) });
  }
  if (!asked?.reachable) {
    const target = targetPercent(asked?.target ?? 0);
    const best = surestRow(found.curve ?? []);
    if (!best) {
      return t("ui.likely.unreachable", { target });
    }
    // the reason in plain words next to the message: even all right, a few images leave a wide interval
    const values = { target, right: formatNumber(best.right), n: formatNumber(best.n), low: percentDown(best.accuracy.low) };
    return t("ui.likely.unreachable_why", values);
  }
  if (asked.apart?.accuracy) {  // what to expect on new images: counted with the level the other images give
    return t("ui.likely.reached_apart", { cover: coverText(asked.apart, found.n), right: rightText(asked.apart.accuracy) });
  }
  return t("ui.likely.reached", { cover: coverText(asked.level, found.n), right: rightText(asked.level.accuracy) });
}

/**
 * Tell whether the level the target reaches is the one already kept for the next round (Use would keep it again).
 * @param {Object|null|undefined} choice - the `likely_choice` of the version.
 * @param {Object} found - the coverage answer with `target`.
 * @returns {boolean} true when the kept choice has the same target and level.
 */
export function isKept(choice, found) {
  const asked = found.target;
  return Boolean(choice && asked?.reachable && choice.target === asked.target && choice.level === asked.level.level);
}

/**
 * Draw "Not enough data" with its floor, and no curve.
 * @param {Object} found - the coverage answer with status `not_enough_data`.
 * @param {string} type - the annotation type (the anomaly type has a floor per side).
 * @returns {Array<HTMLElement>} the note and the link that keeps more images to measure.
 */
function drawShort(found, type) {
  const floor = t(type === ANOMALY ? "ui.likely.floor_side" : "ui.likely.floor_class", { floor: found.floor });
  return [el("p", { class: "short-cell" }, el("span", { class: "ring-dashed", "aria-hidden": "true" }), el("span", { text: t("ui.likely.not_enough") })), el("p", { class: "muted" }, floor, " ", reserveLink())];
}

/**
 * Draw the line of the level kept for the next round, with the way back to the version's own level.
 * @param {Object} s - the state of the card.
 * @returns {HTMLElement|null} the line, or null without a choice.
 */
function drawChosen(s) {
  const choice = s.card?.likely_choice;
  if (!choice) {
    return null;
  }
  const back = el("button", { type: "button", class: "btn btn-link btn-sm", text: t("ui.likely.forget"), onclick: () => forget(s) });
  return el("div", { class: "likely-chosen", role: "note" }, el("p", { text: choiceText(s.card.number, choice, s.type) }), back);
}

/**
 * Draw the line of the level the version used when a target was chosen before it was made: the level that reaches
 * it, or its own with the reason, said plainly.
 * @param {Object} s - the state of the card.
 * @returns {HTMLElement|null} the line, or null when the version was made without a target.
 */
function drawUsed(s) {
  const used = s.card?.likely_level;
  if (!used?.target) {
    return null;
  }
  const own = used.source !== "target";
  return el("p", { class: own ? "notice-inline likely-used" : "muted likely-used", role: "note", text: usedText(s.card.number, used, s.type) });
}

/**
 * Draw the target field, its answer and, when there is a level to keep, the button that keeps it.
 * @param {Object} s - the state of the card.
 * @param {Object} found - the coverage answer with `target`.
 * @returns {HTMLElement} the block.
 */
function drawTarget(s, found) {
  const input = el("input", { class: "input likely-target-input", id: "likely-target", type: "number", inputmode: "decimal", min: String(TARGET_MIN), max: String(TARGET_MAX), step: "1", value: String(s.target), "aria-describedby": "likely-target-answer likely-target-error" });
  const error = el("p", { class: "field-error", id: "likely-target-error", role: "alert" });
  input.addEventListener("change", () => {
    const share = readTarget(input.value);
    error.textContent = share === null ? t("ui.likely.target_invalid", { min: TARGET_MIN, max: TARGET_MAX }) : "";
    if (share !== null) {
      s.target = Math.round(share * 1000) / 10;
      s.typed = true;  // a share typed here stays while other versions are shown
      load(s);
    }
  });
  const reachable = found.target?.reachable === true;
  // the level kept already says what this target reaches: no sentence that repeats it, nothing to keep again
  const kept = isKept(s.card?.likely_choice, found);
  // nothing to keep (the target is out of reach, the answer says why, or its level is kept already): no button
  const button = el("button", { type: "button", class: "btn btn-primary likely-use", "aria-describedby": "likely-use-help", text: t("ui.likely.use"), onclick: () => choose(s, found) });
  const help = el("p", { class: "muted field-help", id: "likely-use-help", text: t("ui.likely.use_help", { model: s.card.number }) });
  const use = reachable && !kept ? el("div", { class: "likely-actions" }, button, help) : null;
  const field = el("div", { class: "field likely-field" }, el("label", { class: "field-label", for: "likely-target", text: t("ui.likely.target_label") }), el("div", { class: "likely-target-row" }, el("span", { "aria-hidden": "true", text: t("ui.likely.target_before") }), input, el("span", { "aria-hidden": "true", text: t("ui.likely.target_after") })), error);
  const answer = el("p", { id: "likely-target-answer", class: reachable ? "" : "muted", role: "status", hidden: kept, text: targetText(found) });
  return el("div", { class: "likely-target" }, field, answer, use);
}

/**
 * Draw the card for a coverage answer.
 * @param {Object} s - the state of the card.
 * @param {Object} found - `GET .../coverage`.
 * @returns {Array<HTMLElement>} what goes in the body.
 */
export function drawLikely(s, found) {
  if (found.status === "not_enough_data") {
    return [drawUsed(s), ...drawShort(found, s.type)].filter(Boolean);
  }
  if (found.status !== "measured") {
    return [drawUsed(s), el("p", { class: "muted", text: t("ui.likely.none") })].filter(Boolean);
  }
  const differs = s.type === CLASSIFICATION ? setDiffersText(s.card?.measure, found.n, s.card?.measure_not_comparable ?? []) : "";
  // no level answers enough images Likely: the lines above say so, and an empty frame would add nothing
  const drawn = found.curve.some((row) => row.enough && row.accuracy);
  const measured = drawn ? el("p", { class: "muted", text: [t("ui.likely.measured", { count: found.n, shown: found.n }), differs].filter(Boolean).join(" ") }) : null;
  // the measure of a classification version already gives these numbers right above: they are not written twice
  const now = s.card?.measure?.likely ? null : el("p", { class: "likely-now-line", text: nowText(found, s.type) });
  return [now, drawUsed(s), drawChosen(s), drawTarget(s, found), drawn ? drawLikelyChart(found) : null, measured].filter(Boolean);
}

/**
 * Read and draw the curve of the version and target chosen; an answer is kept, so going back is instant.
 * @param {Object} s - the state of the card.
 */
async function load(s) {
  if (!s.card) {
    return;
  }
  const waiting = waitingKey(s.card.measure, "ui.likely.not_measured");
  if (waiting) {
    s.body.replaceChildren(el("p", { class: "muted", text: t(waiting) }));
    return;
  }
  const key = `${s.card.number}:${s.target}`;
  const token = ++s.token;
  if (!s.cache.has(key)) {
    s.body.setAttribute("aria-busy", "true");
  }
  try {
    const found = s.cache.get(key) ?? await api(`${s.base}/models/${s.card.number}/coverage?target=${s.target / 100}`, { quiet: true });
    s.cache.set(key, found);
    if (token === s.token) {
      const focused = document.activeElement?.id;
      s.body.replaceChildren(...drawLikely(s, found));
      if (focused === "likely-target") {
        s.body.querySelector("#likely-target")?.focus();  // the field keeps the focus while the answer changes
      }
    }
  } catch (error) {
    if (token === s.token) {
      s.body.replaceChildren(el("p", { class: "notice-inline", role: "status", text: likelyErrorText(error) }));
    }
  } finally {
    if (token === s.token) {
      s.body.removeAttribute("aria-busy");
    }
  }
}

/**
 * Keep the level that reaches the target for the next round (nothing else happens).
 * @param {Object} s - the state of the card.
 * @param {Object} found - the coverage answer with a reachable target.
 */
async function choose(s, found) {
  try {
    const answer = await api(`${s.base}/models/${s.card.number}/likely-level`, { method: "PUT", quiet: true, body: { level: found.target.level.level, target: found.target.target } });
    s.card.likely_choice = answer.likely_choice;
    showToast(t("ui.likely.kept", { model: s.card.number }), { kind: "success" });
    load(s);
  } catch (error) {
    showToast(likelyErrorText(error), { kind: "error" });
  }
}

/**
 * Forget the level kept: the version goes back to its own.
 * @param {Object} s - the state of the card.
 */
async function forget(s) {
  try {
    await api(`${s.base}/models/${s.card.number}/likely-level`, { method: "DELETE", quiet: true });
    delete s.card.likely_choice;
    showToast(t("ui.likely.forgotten", { model: s.card.number }), { kind: "success" });
    load(s);
  } catch (error) {
    showToast(errorText(error), { kind: "error" });
  }
}

/**
 * Create the card; it draws nothing until `showLikely` names a version.
 * @param {Object} project - the project with the annotation type worked on.
 * @param {string} base - the address of the type in the API.
 * @returns {Object} the state: `element` is the section.
 */
export function createLikely(project, base) {
  const s = { type: project.type, base, card: null, target: TARGET_DEFAULT, typed: false, cache: new Map(), token: 0 };
  s.body = el("div", { class: "likely-body", "aria-live": "polite" });
  const intro = t(project.type === ANOMALY ? "ui.likely.intro_anomaly" : "ui.likely.intro");
  const head = el("div", { class: "eval-head" }, el("div", {}, el("h2", { id: "evaluate-likely-title", text: t("ui.likely.title") }), el("p", { class: "muted", text: intro }), el("p", { class: "muted", text: t("ui.help.terms.levels") })));
  s.element = el("section", { class: "models-section evaluate-likely", "aria-labelledby": "evaluate-likely-title" }, head, s.body);
  return s;
}

/**
 * Give the share the target field starts from for a version: the target in force for the next round (the one chosen
 * last, on any version), else the one the version used, else the default, in percent.
 * @param {Object|null|undefined} card - the version card (`likely_level`).
 * @param {Array<Object>} [cards] - every version card (`likely_choice` on those that have one).
 * @returns {number} the share in percent, for example 96.
 */
export function startTarget(card, cards = []) {
  const saved = latestChoice(cards)?.choice.target ?? card?.likely_level?.target ?? null;
  return typeof saved === "number" ? Math.round(saved * 1000) / 10 : TARGET_DEFAULT;
}

/**
 * Show the card of a version; the target field starts from the target in force unless a share was typed.
 * @param {Object} s - the state of the card.
 * @param {Object} card - the version card.
 * @param {Array<Object>} [cards] - every version card, to find the target chosen last.
 */
export function showLikely(s, card, cards = []) {
  s.card = card;
  if (!s.typed) {
    s.target = startTarget(card, cards);
  }
  load(s);
}
