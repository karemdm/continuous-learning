/**
 * The folded model line of the Learn panel ("Version m3, learned from 11 examples. Details", Data and Label)
 * and its **Change version**: a small picker that lists the versions of the type with their measured score, when
 * there is one, and marks the current version. Choosing one runs the same Make current flow and dialog as Models > Versions
 * (`version-actions.js`): its kept answers are written as the suggestions, nothing learns again and no label changes.
 * The line names the current version, the one that suggests (the pinned one, else the newest). When it is not the
 * newest, the line says so; when another version measures clearly better on the same images kept to measure, too.
 * @module components/learn-fold
 */

import { openDialog } from "../shell/dialog.js";
import { el } from "../shell/dom.js";
import { formatDecimal, formatNumber } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { icon } from "../shell/icons.js";
import { betterVersion, measureStatus } from "../shell/measure.js";
import { headName } from "./learn-texts.js";
import { confirmMakeCurrent, makeCurrent, writesSuggestions } from "./version-actions.js";
import { referenceCell, versionName } from "./version-card.js";

/**
 * Create the Change version button of the model line.
 * @param {Object} options - how it works.
 * @param {string} options.base - the API path of the project type.
 * @param {AbortSignal} options.signal - aborted when the page is left.
 * @param {Function} options.families - gives the family catalogue (to name each version).
 * @param {Function} options.onChanged - called (async) after the current version changed and after its suggestions
 *   are written: the panel and the screen read them again.
 * @returns {{element: HTMLElement, update: Function}} the button, and `update(info, busy)` that takes the models read
 *   by the panel (`{models, current}`) and whether a learning runs (the button is then disabled).
 */
export function createVersionSwitch({ base, signal, families, onChanged }) {
  const s = { base, signal, families, onChanged, info: null };
  s.button = el("button", { type: "button", class: "btn btn-secondary btn-sm learn-switch", "aria-haspopup": "dialog", onclick: () => openPicker(s) }, el("span"));
  return { element: s.button, update: (info, busy) => update(s, info, busy) };
}

/**
 * Show the button only while there are two versions or more to choose from.
 * @param {Object} s - the state of the switch.
 * @param {Object|null} info - the models read by the panel.
 * @param {boolean} busy - a learning runs.
 */
function update(s, info, busy) {
  s.info = info;
  s.button.lastElementChild.textContent = t("ui.learn.switch");
  s.button.hidden = (info?.models?.length ?? 0) < 2;
  s.button.disabled = busy;
}

/**
 * Say, next to the model line, that the suggestions come from an earlier version than the newest.
 * @param {Object|null} info - the models read by the panel (`models` newest first, `current`).
 * @returns {string} for example "Earlier version: the latest is m4.", or "" when the newest writes them.
 */
export function earlierText(info) {
  const newest = info?.models?.[0]?.number;
  const current = suggestingOf(info);
  return current !== null && newest !== undefined && current !== newest ? t("ui.learn.switch.earlier", { newest }) : "";
}

/**
 * Give the current version: the one that suggests (the pinned one, else the newest).
 * @param {Object|null} info - the models read by the panel (`suggesting`, `current`).
 * @returns {number|null} its number, or null while no version suggests.
 */
export function suggestingOf(info) {
  return info?.suggesting ?? info?.current ?? null;
}

/**
 * Say, next to the model line, that another version measures clearly better on the same images kept to measure.
 * @param {Object|null} info - the models read by the panel.
 * @returns {string} for example "m9 measures clearly better (1.00 against 0.52).", or "".
 */
export function betterLine(info) {
  const better = betterVersion(info?.models ?? [], suggestingOf(info));
  return better ? t("ui.learn.switch.better", { better: better.number, value: formatDecimal(better.value, 2), own: formatDecimal(better.own, 2) }) : "";
}

/**
 * Write the measured score of a version, when it has one.
 * @param {Object} card - a model card.
 * @returns {string} for example "macro-F1 0.82 [0.70–0.90] · n 20", or "Not measured".
 */
function scoreText(card) {
  return measureStatus(card.measure) === "measured" ? referenceCell(card) : t("ui.learn.switch.unmeasured");
}

/**
 * Draw one version of the picker: its number, family and score; the current one is marked and cannot be chosen.
 * @param {Object} s - the state of the switch.
 * @param {Object} card - a model card.
 * @param {Function} close - closes the picker.
 * @returns {HTMLElement} the item of the list.
 */
function choiceItem(s, card, close) {
  const current = card.number === (suggestingOf(s.info) ?? s.info.models[0].number);
  const mark = current ? el("span", { class: "badge badge-brand" }, icon("check"), el("span", { text: t("ui.models.versions.current") })) : null;
  const button = el("button", { type: "button", class: "btn btn-secondary version-choice", disabled: current, "aria-current": current ? "true" : null }, el("span", { class: "version-choice-name" }, el("strong", { text: `m${card.number}` }), el("span", { class: "muted", text: `${versionName(card, s.families())} · ${headName(card)}` }), mark), el("span", { class: "version-choice-score muted", text: scoreText(card) }));
  button.addEventListener("click", () => {
    close();
    choose(s, card.number);
  });
  return el("li", {}, button);
}

/**
 * Open the picker of the versions.
 * @param {Object} s - the state of the switch.
 */
function openPicker(s) {
  const models = s.info?.models ?? [];
  const list = el("ul", { class: "version-choices" });
  const body = el("div", { class: "form" }, el("p", { text: t("ui.learn.switch.intro") }), list);
  const dialog = openDialog({ title: t("ui.learn.switch.title"), body });
  list.append(...models.map((card) => choiceItem(s, card, dialog.close)));
}

/**
 * Ask, then make the chosen version current (the same flow as Models > Versions).
 * @param {Object} s - the state of the switch.
 * @param {number} number - the version chosen.
 * @returns {Promise<void>} resolves when its suggestions are written or it was not confirmed.
 */
async function choose(s, number) {
  const card = s.info.models.find((item) => item.number === number);
  const writes = writesSuggestions(card);
  const confirmed = await confirmMakeCurrent({ number, current: suggestingOf(s.info), answers: writes });
  if (confirmed) {
    await makeCurrent({ base: s.base, signal: s.signal, reload: s.onChanged }, number, writes);
  }
}

/**
 * Say which version the fold describes and how much it learned from: examples, or images for a type of objects.
 * @param {Object} s - the state of the Learn panel (`toTrain`).
 * @param {Object|null} shown - the model card the line describes.
 * @returns {string} the sentence, or "" when there is no version.
 */
function foldLine(s, shown) {
  const examples = shown?.support?.n ?? 0;
  if (!shown || examples <= 0) {
    return shown ? t("ui.learn.fold.bare", { model: shown.number }) : "";
  }
  const key = s.toTrain ? "ui.learn.fold.images" : "ui.learn.fold";
  return t(key, { model: shown.number, examples, n: formatNumber(examples) });
}

/**
 * Draw the one line of the fold and open it only while there is something to act on.
 * @param {Object} s - the state of the Learn panel (`folded`, `summary`, `line`, `hint`, `switcher`, `acting`).
 * @param {Object|null} shown - the model card the line describes.
 * @param {boolean} fresh - true when examples came after the newest version (learning again changes something).
 */
export function paintFold(s, shown, fresh) {
  s.foldRow.hidden = !shown || (s.line.hidden && s.hint.hidden);
  s.summary.querySelector(".learn-summary-text").textContent = [foldLine(s, shown), earlierText(s.info), betterLine(s.info)].filter(Boolean).join(" ");
  s.summary.querySelector(".learn-summary-more").textContent = t("ui.learn.fold.details");
  s.switcher.update(s.info, s.running !== null);
  if (fresh !== s.acting) {
    s.folded.open = fresh && s.openFold;
    s.acting = fresh;
  }
}
