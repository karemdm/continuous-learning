/**
 * Compare two versions: pick the one compared against (A) and the one judged (B), and read the verdict of the paired
 * group bootstrap on the reference images both answered: Better, No clear difference, Worse or Not enough data, always
 * with n, the number of near-duplicate groups and the interval of the difference. The verdict never promotes
 * anything: only a person makes a version current, and the sentence says so.
 * @module components/compare-panel
 */

import { ApiError, api, errorText } from "../shell/api.js";
import { el } from "../shell/dom.js";
import { formatDecimal, formatNumber } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { icon } from "../shell/icons.js";
import { VERDICTS, classesBelowFloor, signedRange } from "../shell/measure.js";
import { versionName } from "./version-card.js";
import { tile } from "./run-detail.js";

const VERDICT_TEXT = {
  better: "ui.models.compare.verdict.better",
  no_clear_difference: "ui.models.compare.verdict.no_clear_difference",
  worse: "ui.models.compare.verdict.worse",
  not_enough_data: "ui.models.compare.verdict.not_enough_data",
};
const VERDICT_HELP = {
  better: "ui.models.compare.help.better",
  no_clear_difference: "ui.models.compare.help.no_clear_difference",
  worse: "ui.models.compare.help.worse",
  not_enough_data: "ui.models.compare.help.not_enough_data",
};

/**
 * Draw the verdict of a comparison.
 * @param {Object} result - the answer of `GET .../models/compare`.
 * @param {Array<Object>} families - the family catalogue (names of the two sides).
 * @param {Array<Object>} cards - the version cards (names of the two sides).
 * @param {Array<Object>} classes - the classes of the type.
 * @returns {HTMLElement} the verdict, the numbers of both sides and the classes behind the n.
 */
export function drawVerdict(result, families, cards, classes) {
  const a = result.a.model;
  const b = result.b.model;
  const info = VERDICTS[result.verdict] ?? VERDICTS.no_clear_difference;
  const badge = el("span", { class: `badge ${info.tone}` }, icon(info.icon), el("span", { text: t(VERDICT_TEXT[result.verdict], { a: `m${a}`, b: `m${b}` }) }));
  const lines = [el("p", { class: "compare-help", text: t(VERDICT_HELP[result.verdict], { a: `m${a}`, b: `m${b}`, floor: result.floor }) })];
  if (result.difference) {
    lines.unshift(el("p", { class: "compare-difference" }, el("strong", { text: t("ui.models.compare.difference", { b: `m${b}`, a: `m${a}` }) }), el("span", { class: "mono", text: ` ${signedRange(result.difference)}` })));
  }
  const side = (item, card) => (item.macro_f1 === null || item.accuracy === null
    ? tile(`m${item.model} · ${t("ui.evaluate.macro")}`, "–", versionName(card, families))
    : tile(`m${item.model} · ${t("ui.evaluate.macro")}`, formatDecimal(item.macro_f1.value), `${t("ui.models.measure.interval", { low: formatDecimal(item.macro_f1.low), high: formatDecimal(item.macro_f1.high) })} · ${t("ui.evaluate.accuracy")} ${formatDecimal(item.accuracy.value)} · ${versionName(card, families)}`));
  const cardOf = (number) => cards.find((card) => card.number === number) ?? { family: "" };
  const tiles = el("div", { class: "metrics" }, side(result.a, cardOf(a)), side(result.b, cardOf(b)), tile(t("ui.models.compare.n"), formatNumber(result.n), t("ui.models.compare.groups", { groups: formatNumber(result.groups) })));
  const names = new Map(classes.map((item) => [item.id, item.name]));
  const below = new Set(classesBelowFloor(result.classes, result.floor));
  const rows = result.classes.map((item) => el("tr", {}, el("td", { text: names.get(item.class) ?? item.class }), el("td", { class: "num", text: formatNumber(item.n) }), el("td", { text: below.has(item.class) ? t("ui.models.compare.below", { floor: result.floor }) : "" })));
  const table = el("details", { class: "run-params" }, el("summary", { text: t("ui.models.compare.classes") }), el("div", { class: "table-frame" }, el("table", { class: "table" }, el("caption", { class: "sr-only", text: t("ui.models.compare.classes") }), el("thead", {}, el("tr", {}, el("th", { scope: "col", text: t("ui.models.compare.class") }), el("th", { scope: "col", class: "num", text: t("ui.models.compare.images") }), el("th", { scope: "col", text: "" }))), el("tbody", {}, ...rows))));
  return el("div", { class: "compare-result", role: "status" }, el("div", { class: "compare-verdict" }, badge), ...lines, tiles, el("p", { class: "muted", text: t("ui.models.compare.n_note") }), el("p", { class: "muted", text: t("ui.models.compare.never") }), table);
}

/**
 * Create the panel.
 * @param {Object} ctx - what the page knows (`base`, `families`, `info`, `project`).
 * @returns {{element: HTMLElement, repaint: Function, setPair: Function}} the panel, a function that draws it again
 *   (the versions changed) and one that picks the pair to compare (and compares).
 */
export function createComparePanel(ctx) {
  let a = null;
  let b = null;
  let token = 0;
  let asked = "";  // the pair and the versions of the last request: the same one is not sent again
  const selectA = el("select", { class: "input", id: "compare-a", onchange: () => change() });
  const selectB = el("select", { class: "input", id: "compare-b", onchange: () => change() });
  const result = el("div", { class: "compare-out" });
  const element = el("section", { class: "models-section", "aria-labelledby": "compare-title" }, el("h2", { id: "compare-title", text: t("ui.models.compare.title") }), el("p", { class: "muted", text: t("ui.models.compare.intro") }), el("div", { class: "compare-pick" }, el("div", { class: "field" }, el("label", { class: "field-label", for: "compare-a", text: t("ui.models.compare.against") }), selectA), el("div", { class: "field" }, el("label", { class: "field-label", for: "compare-b", text: t("ui.models.compare.judged") }), selectB)), result);

  /**
   * Fill both lists with the versions.
   */
  function fill() {
    const cards = ctx.info().models;
    for (const [select, value] of [[selectA, a], [selectB, b]]) {
      select.replaceChildren(...cards.map((card) => el("option", { value: String(card.number), text: `m${card.number} · ${versionName(card, ctx.families)}` })));
      select.value = String(value ?? cards[0]?.number ?? "");
    }
  }

  /**
   * Compare the pair that is picked.
   * @returns {Promise<void>} resolves when the verdict is drawn (or the reason it cannot be).
   */
  async function change() {
    a = Number(selectA.value);
    b = Number(selectB.value);
    const key = `${a}:${b}:${ctx.info().models.map((card) => `${card.number}.${card.measure?.n ?? 0}`).join(",")}`;
    if (key === asked) {
      return;
    }
    asked = key;
    const mine = ++token;
    if (a === b || Number.isNaN(a) || Number.isNaN(b)) {
      result.replaceChildren(el("p", { class: "muted", text: t("ui.models.compare.same") }));
      return;
    }
    result.replaceChildren(el("p", { class: "muted", role: "status", text: t("ui.models.compare.working") }));
    try {
      const answer = await api(`${ctx.base}/models/compare?a=${a}&b=${b}`, { quiet: true });
      if (mine === token) {
        result.replaceChildren(drawVerdict(answer, ctx.families, ctx.info().models, ctx.project.classes));
      }
    } catch (error) {
      if (mine === token) {
        result.replaceChildren(el("p", { class: "pick-reason", role: "alert", text: error instanceof ApiError ? errorText(error) : String(error) }));
      }
    }
  }

  /**
   * Pick the pair, draw the lists and compare.
   * @param {number} against - the version compared against (A).
   * @param {number} judged - the version judged (B).
   */
  function setPair(against, judged) {
    a = against;
    b = judged;
    fill();
    change();
  }

  /**
   * Draw the panel again after the versions changed, keeping the pair when both still exist.
   */
  function repaint() {
    const cards = ctx.info().models;
    element.hidden = cards.length < 2;
    const numbers = new Set(cards.map((card) => card.number));
    if (!numbers.has(a) || !numbers.has(b) || a === b) {
      [b, a] = [cards[0]?.number ?? null, cards[1]?.number ?? null];
    }
    fill();
    if (!element.hidden) {
      change();
    }
  }

  repaint();
  return { element, repaint, setPair };
}
