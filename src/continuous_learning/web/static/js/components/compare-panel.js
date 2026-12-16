/**
 * Compare two versions: pick the one compared against (A) and the one judged (B), and read the verdict of the paired
 * group bootstrap on the reference images both answered: Better, No clear difference, Worse or Not enough data, always
 * with n, the number of near-duplicate groups and the interval of the difference. The panel follows `result.primary`:
 * the macro-F1 for classification, the image AUROC for the anomaly type, mAP50 for boxes, the mask mAP50 for separate
 * objects and the mIoU for the class of each pixel (with the difference bar, the table per class, the notices and the
 * recall at the saved thresholds). A comparison of boxes that takes longer runs as a job: the strip shows its progress
 * and Cancel, and the result replaces it in place. The verdict never promotes anything: only a person makes a version
 * current, and the sentence says so.
 * @module components/compare-panel
 */

import { ApiError, api, errorText, quietly } from "../shell/api.js";
import { el, svg } from "../shell/dom.js";
import { formatDecimal, formatList, formatNumber } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { icon } from "../shell/icons.js";
import { classesBelowFloor, differenceScale, leftOutText, measureStatus, placeOnScale, signedRange, signedValue, similarText } from "../shell/measure.js";
import { FINISHED_STATES, pollJob } from "../shell/poll.js";
import { readSetting, writeSetting } from "../shell/store.js";
import { createCompareGroups, hideCompareGroups, showCompareGroups } from "./compare-groups.js";
import { reserveLink } from "./reserve-link.js";
import { versionName } from "./version-card.js";
import { tile } from "./run-detail.js";
import { VERDICT_TEXT } from "./verdict-text.js";

const VERDICT_HELP = {
  better: "ui.models.compare.help.better",
  no_clear_difference: "ui.models.compare.help.no_clear_difference",
  worse: "ui.models.compare.help.worse",
  not_enough_data: "ui.models.compare.help.not_enough_data",
};
/** The name of each side of a comparison of the anomaly type. */
// the sentence over the two lists, by annotation type (the types of boxes, polygons and masks share one)
const INTRO_TEXT = { classification: "ui.models.compare.intro", anomaly: "ui.models.compare.intro_anomaly", segmentation: "ui.models.compare.intro_segmentation" };
/**
 * The words and fields of each comparison that lists the classes (boxes, separate objects and regions): the figure
 * of a side, what a class counts, and the texts that differ.
 */
const MEASURES = {
  map50: { side: "map50", count: "instances", metric: null, difference: "ui.models.compare.difference_boxes", sentence: "ui.models.compare.sentence_boxes", short: "ui.models.compare.short_boxes", note: "ui.models.compare.n_boxes_note", column: "ui.models.compare.boxes", few: "ui.models.compare.few_boxes", fewHelp: "ui.models.compare.few_boxes_help", blocked: "ui.models.compare.blocked" },
  mask_map50: { side: "map50", count: "instances", metric: "ui.models.compare.metric_mask_ap", difference: "ui.models.compare.difference_masks", sentence: "ui.models.compare.sentence_masks", short: "ui.models.compare.short_masks", note: "ui.models.compare.n_masks_note", column: "ui.models.compare.masks", few: "ui.models.compare.few_masks", fewHelp: "ui.models.compare.few_masks_help", blocked: "ui.models.compare.blocked_masks" },
  miou: { side: "miou", count: "pixels", metric: "ui.models.compare.metric_miou", difference: "ui.models.compare.difference_miou", sentence: "ui.models.compare.sentence_miou", short: "ui.models.compare.short_regions", note: "ui.models.compare.n_pixels_note", column: "ui.models.compare.pixels", few: "ui.models.compare.few_pixels", fewHelp: "ui.models.compare.few_pixels_help", blocked: "ui.models.compare.blocked" },
};
const SIDE_TEXT = { normal: "ui.models.compare.side_normal", abnormal: "ui.models.compare.side_abnormal" };
/** The look of the verdict strip: its tone and the icon that goes with the word (never the colour alone). */
const STRIP = {
  better: { tone: "compare-strip-ok", icon: "check" },
  no_clear_difference: { tone: "", icon: "minus" },
  worse: { tone: "compare-strip-warn", icon: "down" },
  not_enough_data: { tone: "compare-strip-none", icon: "status_none" },
};
/** The width of the difference bar in its own units (the svg scales to its box). */
const BAR = { width: 240, height: 28 };
const SEEN_KEY = "compare_help_seen_";

/**
 * Name the class of a row.
 * @param {Map<string, string>} names - class id to name.
 * @param {string} id - the class id.
 * @returns {string} its name, or the id when the class is gone.
 */
function className(names, id) {
  return names.get(id) ?? id;
}

/**
 * Draw the verdict strip: icon, word and, for boxes, why a verdict was held back.
 * @param {Object} result - the comparison.
 * @returns {HTMLElement} the strip.
 */
function verdictStrip(result) {
  const names = { a: `m${result.a.model}`, b: `m${result.b.model}` };
  const look = STRIP[result.verdict] ?? STRIP.no_clear_difference;
  const words = [el("strong", { class: "compare-strip-word", text: t(VERDICT_TEXT[result.verdict], names) })];
  if (result.blocked) {
    const found = result.difference?.low > 0 ? result.discordant.b_only : result.discordant.a_only;
    words.push(el("span", { class: "compare-strip-note", text: t(result.primary === "macro_f1" ? "ui.models.compare.blocked_images" : (MEASURES[result.primary] ?? MEASURES.map50).blocked, { found: formatNumber(found), floor: formatNumber(result.discordant.floor) }) }));
  }
  return el("div", { class: `compare-strip ${look.tone}`.trim(), "data-verdict": result.verdict }, icon(look.icon), el("div", { class: "compare-strip-text" }, ...words));
}

/**
 * Write the p-value of the McNemar test (never a bare zero).
 * @param {number} value - the p-value.
 * @returns {string} for example "p = 0.031", or "p < 0.001".
 */
function pValueText(value) {
  return value < 0.001 ? t("ui.models.compare.mcnemar_small") : t("ui.models.compare.mcnemar_p", { p: formatDecimal(value, 3) });
}

/**
 * Make the line that says how many images kept to measure the comparison left out of both versions because each is
 * nearly the same as an example one of them learned from.
 * @param {Object} result - the answer of `GET .../models/compare` (`similar_to_example`).
 * @returns {HTMLElement|null} the line (for boxes, or for polygons and masks), or null when none was left out.
 */
function similarLine(result) {
  const text = similarText(result, "ui.models.compare.similar");
  return text ? el("p", { class: "muted compare-line", text }) : null;
}

/**
 * Make the line that says how many difficult reference boxes the comparison of boxes left out of both versions.
 * @param {Object} result - the answer of `GET .../models/compare` (`left_out`).
 * @returns {HTMLElement|null} the line (for boxes, or for polygons and masks), or null when none was left out.
 */
function leftOutLine(result) {
  const text = leftOutText(result, result.primary === "map50" ? "ui.models.compare.left_out" : "ui.models.compare.left_out_shapes");
  return text ? el("p", { class: "muted compare-line", text }) : null;
}

/**
 * Draw a comparison with no verdict: the strip, what is missing with the link that keeps images to measure, and the
 * classes or sides behind the n, open; the numbers of both versions are left out, since there is nothing to weigh.
 * @param {Object} result - the answer of `GET .../models/compare` (`verdict` is `not_enough_data`).
 * @param {string} help - the key of the sentence that says what is missing.
 * @param {HTMLDetailsElement} table - the classes or sides with their images.
 * @returns {HTMLElement} the empty state.
 */
function drawNoVerdict(result, help, table) {
  table.open = true;
  const text = t(help, { a: `m${result.a.model}`, b: `m${result.b.model}`, floor: result.floor });
  return el("div", { class: "compare-result", role: "status" }, verdictStrip(result), el("p", { class: "compare-help" }, text, " ", reserveLink()), table);
}

/**
 * Draw the verdict of a comparison of classification.
 * @param {Object} result - the answer of `GET .../models/compare` (`primary` is `macro_f1`).
 * @param {Array<Object>} families - the family catalogue (names of the two sides).
 * @param {Array<Object>} cards - the version cards (names of the two sides).
 * @param {Array<Object>} classes - the classes of the type.
 * @returns {HTMLElement} the verdict, the numbers of both sides and the classes behind the n.
 */
function drawClassVerdict(result, families, cards, classes) {
  const a = result.a.model;
  const b = result.b.model;
  const lines = [el("p", { class: "compare-help", text: t(VERDICT_HELP[result.verdict], { a: `m${a}`, b: `m${b}`, floor: result.floor }) })];
  if (result.difference) {
    lines.unshift(el("p", { class: "compare-difference" }, el("strong", { text: t("ui.models.compare.difference", { b: `m${b}`, a: `m${a}` }) }), el("span", { text: ` ${signedRange(result.difference)}` })));
  }
  const side = (item, card) => (item.macro_f1 === null || item.accuracy === null
    ? tile(`m${item.model} · ${t("ui.evaluate.macro")}`, "–", versionName(card, families))
    : tile(`m${item.model} · ${t("ui.evaluate.macro")}`, formatDecimal(item.macro_f1.value), `${t("ui.models.measure.interval", { low: formatDecimal(item.macro_f1.low), high: formatDecimal(item.macro_f1.high) })} · ${t("ui.evaluate.accuracy")} ${formatDecimal(item.accuracy.value)} · ${versionName(card, families)}`));
  const cardOf = (number) => cards.find((card) => card.number === number) ?? { family: "" };
  const tiles = el("div", { class: "metrics" }, side(result.a, cardOf(a)), side(result.b, cardOf(b)), tile(t("ui.models.compare.n"), formatNumber(result.n), t("ui.models.compare.groups", { groups: formatNumber(result.groups) })));
  const names = new Map(classes.map((item) => [item.id, item.name]));
  if (result.discordant) {
    lines.push(el("p", { class: "muted", text: t("ui.models.compare.mcnemar", { a: formatNumber(result.discordant.a_only), b: formatNumber(result.discordant.b_only), an: a, bn: b, p: pValueText(result.discordant.p_value) }) }));
  }
  const below = new Set(classesBelowFloor(result.classes, result.floor));
  const rows = result.classes.map((item) => el("tr", {}, el("td", { text: className(names, item.class) }), el("td", { class: "num", text: formatNumber(item.n) }), el("td", { text: below.has(item.class) ? t("ui.models.compare.below", { floor: result.floor }) : "" })));
  const table = el("details", { class: "run-params" }, el("summary", { text: t("ui.models.compare.classes") }), el("div", { class: "table-frame" }, el("table", { class: "table" }, el("caption", { class: "sr-only", text: t("ui.models.compare.classes") }), el("thead", {}, el("tr", {}, el("th", { scope: "col", text: t("ui.models.compare.class") }), el("th", { scope: "col", class: "num", text: t("ui.models.compare.images") }), el("th", { scope: "col", text: "" }))), el("tbody", {}, ...rows))));
  if (result.verdict === "not_enough_data") {
    return drawNoVerdict(result, VERDICT_HELP.not_enough_data, table);
  }
  return el("div", { class: "compare-result", role: "status" }, verdictStrip(result), ...lines, tiles, el("p", { class: "muted", text: t("ui.models.compare.n_note") }), similarLine(result), el("p", { class: "muted", text: t("ui.models.compare.never") }), table);
}

/**
 * Draw the verdict of a comparison of the anomaly type: the image AUROC of both versions on the images kept to
 * measure both scored, the difference with its interval, and the images of each side (Normal, defect).
 * @param {Object} result - the answer of `GET .../models/compare` (`primary` is `auroc`).
 * @param {Array<Object>} families - the family catalogue (names of the two sides).
 * @param {Array<Object>} cards - the version cards (names of the two sides).
 * @returns {HTMLElement} the verdict, the numbers of both versions and the sides behind the n.
 */
function drawAnomalyVerdict(result, families, cards) {
  const a = result.a.model;
  const b = result.b.model;
  const help = result.verdict === "not_enough_data" ? "ui.models.compare.help.not_enough_sides" : VERDICT_HELP[result.verdict];
  const lines = [el("p", { class: "compare-help", text: t(help, { a: `m${a}`, b: `m${b}`, floor: result.floor }) })];
  if (result.difference) {
    lines.unshift(el("p", { class: "compare-difference" }, el("strong", { text: t("ui.models.compare.difference_auroc", { b: `m${b}`, a: `m${a}` }) }), el("span", { text: ` ${signedRange(result.difference)}` })));
  }
  const cardOf = (number) => cards.find((card) => card.number === number) ?? { family: "" };
  const side = (item) => tile(`m${item.model} · ${t("ui.models.compare.auroc")}`, item.auroc === null ? "–" : formatDecimal(item.auroc), versionName(cardOf(item.model), families));
  const tiles = el("div", { class: "metrics" }, side(result.a), side(result.b), tile(t("ui.models.compare.n"), formatNumber(result.n), t("ui.models.compare.groups", { groups: formatNumber(result.groups) })));
  const rows = result.sides.map((item) => el("tr", {}, el("td", { text: t(SIDE_TEXT[item.side]) }), el("td", { class: "num", text: formatNumber(item.n) }), el("td", { text: item.n < result.floor ? t("ui.models.compare.below", { floor: result.floor }) : "" })));
  const table = el("details", { class: "run-params" }, el("summary", { text: t("ui.models.compare.sides") }), el("div", { class: "table-frame" }, el("table", { class: "table" }, el("caption", { class: "sr-only", text: t("ui.models.compare.sides") }), el("thead", {}, el("tr", {}, el("th", { scope: "col", text: t("ui.models.compare.side") }), el("th", { scope: "col", class: "num", text: t("ui.models.compare.images") }), el("th", { scope: "col", text: "" }))), el("tbody", {}, ...rows))));
  if (result.verdict === "not_enough_data") {
    return drawNoVerdict(result, help, table);
  }
  return el("div", { class: "compare-result", role: "status" }, verdictStrip(result), ...lines, tiles, el("p", { class: "muted", text: t("ui.models.compare.n_note") }), similarLine(result), el("p", { class: "muted", text: t("ui.models.compare.never") }), table);
}

/**
 * Draw a difference on its scale: a dashed zero line, the 95% range as a 2 px line with an end tick on each side and
 * a dot for the value (no track, so it does not read as a control). It is an image whose label has the numbers.
 * @param {{value: number, low: number, high: number}} estimate - the difference with its interval.
 * @param {number} scale - the half width of the scale (0.2, or wider when a bound goes past it).
 * @param {boolean} [ticks=true] - draw the axis labels under it (the rows of a table share the axis of its header).
 * @returns {SVGSVGElement} the bar.
 */
function differenceBar(estimate, scale, ticks = true) {
  const height = ticks ? BAR.height : 14;
  const root = svg("svg", { class: `difference-bar${ticks ? "" : " difference-bar-small"}`, viewBox: `-10 0 ${BAR.width + 20} ${height}`, role: "img", "aria-label": differenceWords(estimate), focusable: "false" });
  const at = (value) => placeOnScale(value, scale) * BAR.width;
  const [low, high, point] = [at(estimate.low), at(estimate.high), at(estimate.value)];
  root.append(
    svg("line", { class: "difference-zero", x1: at(0), x2: at(0), y1: 0, y2: 14 }),
    svg("line", { class: "difference-band", x1: low, x2: high, y1: 7, y2: 7 }),
    svg("line", { class: "difference-cap", x1: low, x2: low, y1: 3, y2: 11 }),
    svg("line", { class: "difference-cap", x1: high, x2: high, y1: 3, y2: 11 }),
    svg("circle", { class: "difference-point", cx: point, cy: 7, r: 3 }),
  );
  if (ticks) {
    for (const [value, anchor] of [[-scale, "start"], [0, "middle"], [scale, "end"]]) {
      root.append(svg("text", { class: "difference-tick", x: at(value), y: height - 1, "text-anchor": anchor }, signedValue(value, 1)));
    }
  }
  return root;
}

/**
 * Write a difference in words for a screen reader and the tooltip.
 * @param {{value: number, low: number, high: number}} estimate - the difference.
 * @returns {string} "Difference +0.06, 95% range +0.01 to +0.11".
 */
function differenceWords(estimate) {
  return t("ui.models.compare.bar_text", { d: signedValue(estimate.value), lo: signedValue(estimate.low), hi: signedValue(estimate.high) });
}

/**
 * Draw the notices of a comparison of boxes as a row of neutral notes (only those that are true): each states a
 * limit of the method, which is not a warning.
 * @param {Object} result - the comparison.
 * @returns {HTMLElement|null} the chips, or null when there is none.
 */
function noticeChips(result) {
  const chips = [];
  if (result.approximate) {
    chips.push(["ui.models.compare.approximate", "ui.models.compare.approximate_help"]);
  }
  if (!result.groups_computed) {
    chips.push(["ui.models.compare.no_groups", "ui.models.compare.no_groups_help"]);
  }
  if (result.small_sample) {
    const words = MEASURES[result.primary] ?? MEASURES.map50;
    chips.push([words.few, words.fewHelp]);
  }
  if (chips.length === 0) {
    return null;
  }
  return el("ul", { class: "compare-chips", "aria-label": t("ui.models.compare.notices") }, ...chips.map(([label, help]) => el("li", { class: "chip chip-note", tabindex: "0", title: t(help) }, icon("info"), el("span", { text: t(label) }), el("span", { class: "sr-only", text: `: ${t(help)}` }))));
}

/**
 * Draw the disclosure of what the range does not cover: open by itself on the first verdict of a project.
 * @param {string} projectId - the project (the browser remembers per project that it was seen).
 * @returns {HTMLElement} the disclosure.
 */
function notCovered(projectId) {
  const seen = readSetting(SEEN_KEY + projectId) === "1";
  const details = el("details", { class: "compare-not-covered", open: !seen }, el("summary", { text: t("ui.models.compare.not_covered") }), el("p", { class: "compare-help", text: t("ui.models.compare.not_covered_text") }));
  writeSetting(SEEN_KEY + projectId, "1");
  return details;
}

/**
 * Draw one row of the table of the classes of a comparison of boxes.
 * @param {Object} item - the class of the comparison.
 * @param {Map<string, string>} names - class id to name.
 * @param {number} scale - the half width of the difference scale.
 * @param {string} a - the name of the version compared against.
 * @param {string} b - the name of the version judged.
 * @param {string} primary - the primary metric of the comparison (what a class counts).
 * @returns {HTMLElement} the row.
 */
function boxClassRow(item, names, scale, a, b, primary) {
  const count = (MEASURES[primary] ?? MEASURES.map50).count;
  const cells = [el("th", { scope: "row", text: className(names, item.class) }), el("td", { class: "num", text: formatNumber(item[count]) })];
  if (!item.enough) {
    return el("tr", { class: "compare-row-short" }, ...cells, el("td", { class: "num", text: "–" }), el("td", { class: "num", text: "–" }), el("td", {}, el("span", { class: "compare-short" }, icon("status_none"), el("span", { text: t("ui.models.compare.not_enough_n", { n: formatNumber(primary === "miou" ? item.images : item[count]) }) }))), el("td", { text: "" }));
  }
  const note = item.verdict === "worse" ? t("ui.models.compare.worse_on", { b, class: className(names, item.class) }) : "";
  return el("tr", {}, ...cells, el("td", { class: "num", "data-label": a, text: formatDecimal(item.a) }), el("td", { class: "num", "data-label": b, text: formatDecimal(item.b) }), el("td", { class: "compare-cell-difference", title: differenceWords(item.difference) }, differenceBar(item.difference, scale, false), el("span", { text: signedRange(item.difference) })), el("td", { text: note }));
}

/**
 * Draw the table of the classes of a comparison of boxes, with the classes only one side has apart.
 * @param {Object} result - the comparison.
 * @param {Map<string, string>} names - class id to name.
 * @param {number} scale - the half width of the difference scale.
 * @returns {HTMLElement} the table and its caption.
 */
function boxClassTable(result, names, scale) {
  const a = `m${result.a.model}`;
  const b = `m${result.b.model}`;
  const columns = [[t("ui.models.compare.class"), ""], [t((MEASURES[result.primary] ?? MEASURES.map50).column), "num"], [a, "num"], [b, "num"], [t("ui.models.compare.difference_short"), ""], [t("ui.models.compare.note"), ""]];
  const axis = el("span", { class: "compare-axis", "aria-hidden": "true" }, ...[-scale, 0, scale].map((value) => el("span", { text: signedValue(value, 1) })));
  const head = el("thead", {}, el("tr", {}, ...columns.map(([text, cls]) => (text === t("ui.models.compare.difference_short") ? el("th", { scope: "col", class: cls }, el("span", { text }), axis) : el("th", { scope: "col", class: cls, text })))));
  const apart = [];
  for (const [side, other] of [["b", "a"], ["a", "b"]]) {
    const only = result.only_in?.[side] ?? [];
    if (only.length === 0) {
      continue;
    }
    const mine = `m${result[side].model}`;
    apart.push(el("tr", { class: "compare-group" }, el("th", { scope: "rowgroup", colspan: "6", text: t("ui.models.compare.only_in", { b: mine }) })));
    for (const id of only) {
      apart.push(el("tr", { class: "compare-row-new" }, el("th", { scope: "row", text: className(names, id) }), el("td", { colspan: "4", text: t("ui.models.compare.new_in", { b: mine }) }), el("td", { text: t("ui.models.compare.new_note", { a: `m${result[other].model}` }) })));
    }
  }
  const rows = result.classes.map((item) => boxClassRow(item, names, scale, a, b, result.primary));
  return el("div", { class: "table-frame compare-table" }, el("table", { class: "table" }, el("caption", { class: "compare-caption", text: t("ui.models.compare.looks") }), head, el("tbody", {}, ...rows, ...apart)));
}

/**
 * Draw the card of the difference of mAP50 with its bar and, under it, the recall at the saved thresholds.
 * @param {Object} result - the comparison of boxes.
 * @param {number} scale - the half width of the difference scale.
 * @returns {HTMLElement} the card.
 */
function differenceCard(result, scale) {
  const a = `m${result.a.model}`;
  const b = `m${result.b.model}`;
  const recall = result.recall?.difference;
  const recallLine = !recall || recall.value === null ? null : el("p", { class: "compare-recall" }, el("span", { text: t("ui.models.compare.recall", { a, b, ra: formatDecimal(result.a.recall), rb: formatDecimal(result.b.recall), ta: formatDecimal(result.a.threshold), tb: formatDecimal(result.b.threshold) }) }), el("span", { text: ` ${signedRange(recall)}` }));
  const label = el("figcaption", { class: "metric-label", text: t((MEASURES[result.primary] ?? MEASURES.map50).difference, { b, a }) });
  if (!result.difference) {
    return el("figure", { class: "compare-bar-card" }, label, el("span", { class: "metric-value", text: "–" }), recallLine);
  }
  return el("figure", { class: "compare-bar-card" }, label, el("span", { class: "metric-value", text: signedRange(result.difference) }), differenceBar(result.difference, scale), el("span", { class: "sr-only", text: differenceWords(result.difference) }), recallLine);
}

/**
 * Draw the verdict of a comparison of boxes.
 * @param {Object} result - the answer of `GET .../models/compare` (`primary` is `map50`).
 * @param {Array<Object>} families - the family catalogue (names of the two sides).
 * @param {Array<Object>} cards - the version cards (names of the two sides).
 * @param {Array<Object>} classes - the classes of the type.
 * @param {string} projectId - the project.
 * @returns {HTMLElement} the strip, the sentence, the notices, the tiles, the bar and the table per class.
 */
function drawBoxVerdict(result, families, cards, classes, projectId) {
  const b = `m${result.b.model}`;
  const words = MEASURES[result.primary] ?? MEASURES.map50;
  const names = new Map(classes.map((item) => [item.id, item.name]));
  const scale = differenceScale([result.difference, ...result.classes.map((item) => item.difference)].filter(Boolean));
  const parts = [verdictStrip(result)];
  if (result.difference) {
    parts.push(el("p", { class: "compare-sentence", text: t(words.sentence, { d: signedValue(result.difference.value), lo: signedValue(result.difference.low), hi: signedValue(result.difference.high), n: formatNumber(result.n.images), g: formatNumber(result.groups) }) }));
  } else {
    const short = result.classes.filter((item) => !item.enough).map((item) => className(names, item.class));
    parts.push(el("p", { class: "compare-sentence", text: t(words.short, { floor: result.floor, classes: formatList(short), n: formatNumber(result.n.images), g: formatNumber(result.groups) }) }));
  }
  if (result.verdict !== "worse") {
    for (const item of result.classes.filter((row) => row.verdict === "worse")) {
      parts.push(el("p", { class: "compare-worse-on" }, icon("down"), el("span", { text: t("ui.models.compare.worse_on", { b, class: className(names, item.class) }) })));
    }
  }
  if (result.subset && result.subset.used < result.subset.total) {
    parts.push(el("p", { class: "muted compare-line", text: t("ui.models.compare.subset", { n: formatNumber(result.subset.used), m: formatNumber(result.subset.total) }) }));
  }
  parts.push(el("div", { class: "compare-chip-row" }, noticeChips(result), notCovered(projectId)));
  const cardOf = (number) => cards.find((card) => card.number === number) ?? { family: "" };
  const side = (item) => tile(`m${item.model} · ${words.metric ? t(words.metric) : "mAP50"}`, item[words.side] === null ? "–" : formatDecimal(item[words.side]), versionName(cardOf(item.model), families));
  const tiles = el("div", { class: "metrics compare-tiles" }, side(result.a), side(result.b), tile(t("ui.models.compare.n"), formatNumber(result.n.images), t(words.note, { count: formatNumber(result.n[words.count]), groups: formatNumber(result.groups) })));
  parts.push(el("div", { class: "compare-columns" }, tiles, differenceCard(result, scale)));
  parts.push(similarLine(result), leftOutLine(result));
  parts.push(el("p", { class: "muted compare-line", text: t("ui.models.compare.never") }));
  parts.push(boxClassTable(result, names, scale));
  return el("div", { class: "compare-result compare-boxes", role: "status" }, ...parts);
}

/**
 * Draw the verdict of a comparison.
 * @param {Object} result - the answer of `GET .../models/compare`.
 * @param {Array<Object>} families - the family catalogue (names of the two sides).
 * @param {Array<Object>} cards - the version cards (names of the two sides).
 * @param {Array<Object>} classes - the classes of the type.
 * @param {string} [projectId=""] - the project (remembers that the help was seen).
 * @returns {HTMLElement} the verdict drawn for its primary metric.
 */
function drawVerdict(result, families, cards, classes, projectId = "") {
  if (result.primary in MEASURES) {
    return drawBoxVerdict(result, families, cards, classes, projectId);
  }
  if (result.primary === "auroc") {
    return drawAnomalyVerdict(result, families, cards);
  }
  return drawClassVerdict(result, families, cards, classes);
}

/**
 * Draw the strip of a comparison that is running: its progress and Cancel, in the place of the verdict.
 * @param {Object|null} job - the job as the API gives it (null before it is queued).
 * @param {Function|null} onCancel - called when Cancel is pressed (no button without it).
 * @returns {HTMLElement} the working strip.
 */
function workingStrip(job, onCancel, cancelling = false) {
  const total = job?.progress?.total ?? 0;
  const done = Math.min(job?.progress?.done ?? 0, total);
  const text = total > 0 ? t("ui.models.compare.working_class", { i: formatNumber(Math.min(done + 1, total)), n: formatNumber(total) }) : t("ui.models.compare.working");
  const bar = total > 0 ? el("progress", { class: "compare-progress", max: String(total), value: String(done), "aria-hidden": "true" }) : null;
  const cancel = onCancel ? el("button", { type: "button", class: "btn btn-secondary", disabled: cancelling, onclick: onCancel, text: t(cancelling ? "ui.models.compare.cancelling" : "ui.models.compare.cancel") }) : null;
  return el("div", { class: "compare-strip compare-strip-working", "aria-busy": "true" }, icon("hourglass"), el("div", { class: "compare-strip-text" }, el("span", { role: "status", text }), bar), cancel);
}

/**
 * Build the state of the panel: what the page knows, the pair, the last request and the elements.
 * @param {Object} ctx - what the page knows (see `createComparePanel`).
 * @returns {Object} the state.
 */
function createState(ctx) {
  // asked: the pair and the versions of the last request (the same one is not sent again)
  // following: stops following the job of the previous pair
  const s = { ctx, a: null, b: null, token: 0, asked: "", following: null };
  s.selectA = el("select", { class: "input", id: "compare-a", onchange: () => change(s) });
  s.selectB = el("select", { class: "input", id: "compare-b", onchange: () => change(s) });
  const swap = el("button", { type: "button", class: "btn btn-ghost compare-swap", "aria-label": t("ui.models.compare.swap"), title: t("ui.models.compare.swap"), onclick: () => swapPair(s) }, icon("redo"));
  s.result = el("div", { class: "compare-out" });
  s.intro = el("p", { class: "muted" });
  s.groups = createCompareGroups(ctx.project, ctx.base);
  s.element = el("section", { class: "models-section compare-section", "aria-labelledby": "compare-title", onkeydown: (event) => onKey(s, event) }, el("h2", { id: "compare-title", text: t("ui.models.compare.title") }), s.intro, el("div", { class: "compare-pick" }, el("div", { class: "field" }, el("label", { class: "field-label", for: "compare-a", text: t("ui.models.compare.against") }), s.selectA), swap, el("div", { class: "field" }, el("label", { class: "field-label", for: "compare-b", text: t("ui.models.compare.judged") }), s.selectB)), s.result, s.groups.element);
  return s;
}

/**
 * Swap A and B with the X key when the focus is in the section (never in a text field).
 * @param {Object} s - the state of the panel.
 * @param {KeyboardEvent} event - the key.
 */
function onKey(s, event) {
  if (event.key?.toLowerCase() === "x" && !event.ctrlKey && !event.metaKey && !event.altKey && !["INPUT", "TEXTAREA"].includes(event.target.tagName)) {
    event.preventDefault();
    swapPair(s);
  }
}

/**
 * Swap the version compared against and the one judged, and compare.
 * @param {Object} s - the state of the panel.
 */
function swapPair(s) {
  [s.selectA.value, s.selectB.value] = [s.selectB.value, s.selectA.value];
  change(s);
}

/**
 * Fill both lists with the versions.
 * @param {Object} s - the state of the panel.
 */
function fill(s) {
  const { ctx, a, b } = s;
  const cards = ctx.info().models;
  const kind = cards.find((card) => card.type)?.type ?? "classification";
  s.intro.textContent = t(INTRO_TEXT[kind] ?? "ui.models.compare.intro_boxes");
  const [first, second] = [a ?? cards[0]?.number, b ?? cards.find((card) => card.number !== (a ?? cards[0]?.number))?.number ?? cards[0]?.number];
  for (const [select, value] of [[s.selectA, first], [s.selectB, second]]) {
    select.replaceChildren(...cards.map((card) => el("option", { value: String(card.number), text: `m${card.number} · ${versionName(card, ctx.families)}` })));
    select.value = String(value ?? "");
  }
  keepApart(s);
}

/**
 * Switch off, in each list, the version the other one has picked: a version is never compared with itself.
 * @param {Object} s - the state of the panel.
 */
function keepApart(s) {
  for (const [select, other] of [[s.selectA, s.selectB], [s.selectB, s.selectA]]) {
    for (const option of select.options) {
      option.disabled = option.value === other.value && select.options.length > 1;
    }
  }
}

/**
 * Send the comparison of the pair again, even when it is the one asked last (Try again).
 * @param {Object} s - the state of the panel.
 */
function retry(s) {
  s.asked = "";
  change(s);
}

/**
 * Show that a comparison could not be made, with a way to try again unless the pair can never be compared.
 * @param {Object} s - the state of the panel.
 * @param {unknown} error - what went wrong.
 */
function showFailure(s, error) {
  const reason = error instanceof ApiError ? errorText(error) : String(error);
  const final = error instanceof ApiError && error.code === "models_not_comparable";
  const again = el("button", { type: "button", class: "btn btn-secondary", text: t("ui.retry"), onclick: () => retry(s) });
  const fix = final && error.params?.reason === "no_common_reference" ? reserveLink() : null;  // images kept to measure fix it
  s.result.replaceChildren(el("div", { class: "compare-failed", role: "alert" }, el("p", { class: "pick-reason" }, final ? reason : `${t("ui.models.compare.failed")} ${reason}`, fix ? " " : null, fix), final ? null : again));
}

/**
 * Show that the comparison was cancelled, with a way to start it again.
 * @param {Object} s - the state of the panel.
 */
function showCancelled(s) {
  s.asked = "";
  s.result.replaceChildren(el("div", { class: "compare-failed", role: "status" }, el("p", { class: "muted", text: t("ui.models.compare.cancelled") }), el("button", { type: "button", class: "btn btn-secondary", text: t("ui.retry"), onclick: () => change(s) })));
}

/**
 * Ask the job of a comparison to stop; the strip says so until the job ends.
 * @param {Object} s - the state of the panel.
 * @param {{job: Object, cancelling: boolean}} run - the job followed.
 */
function cancelCompare(s, run) {
  run.cancelling = true;
  s.result.replaceChildren(workingStrip(run.job, () => cancelCompare(s, run), true));
  quietly(api(`/api/jobs/${run.job.id}/cancel`, { method: "POST", quiet: true }));
}

/**
 * Draw the progress of the job of a comparison while it is the one asked last and still runs.
 * @param {Object} s - the state of the panel.
 * @param {{job: Object, cancelling: boolean}} run - the job followed.
 * @param {number} mine - the request number.
 * @param {Object} update - the job as the API gives it now.
 */
function showProgress(s, run, mine, update) {
  if (mine === s.token && !FINISHED_STATES.includes(update.state)) {
    s.result.replaceChildren(workingStrip(update, () => cancelCompare(s, run), run.cancelling));
  }
}

/**
 * Follow the job of a comparison of boxes to its end.
 * @param {Object} s - the state of the panel.
 * @param {Object} job - the queued job.
 * @param {number} mine - the request number (a newer one wins).
 * @returns {Promise<boolean>} true when it is done (its result is now kept), false when the pair changed or the job
 *   was cancelled.
 */
async function followCompare(s, job, mine) {
  s.following = new AbortController();
  const run = { job, cancelling: false };
  s.result.replaceChildren(workingStrip(job, () => cancelCompare(s, run)));
  const ended = await pollJob(job.id, (update) => showProgress(s, run, mine, update), s.following.signal);
  if (ended === null || mine !== s.token) {
    return false;
  }
  if (ended.state === "cancelled" || ended.result?.cancelled) {
    showCancelled(s);
    return false;
  }
  if (ended.state === "failed") {
    throw new ApiError(409, ended.error_code ?? "unknown", ended.error_params ?? {}, "");
  }
  return true;
}

/**
 * Compare the pair that is picked.
 * @param {Object} s - the state of the panel.
 * @returns {Promise<void>} resolves when the verdict is drawn (or the reason it cannot be).
 */
async function change(s) {
  const { ctx } = s;
  const a = Number(s.selectA.value);
  const b = Number(s.selectB.value);
  s.a = a;
  s.b = b;
  keepApart(s);
  const key = `${a}:${b}:${ctx.info().models.map((card) => `${card.number}.${card.measure?.n?.images ?? card.measure?.n ?? 0}`).join(",")}`;
  if (key === s.asked) {
    return;
  }
  s.asked = key;
  const mine = ++s.token;
  s.following?.abort();
  hideCompareGroups(s.groups);
  if (a === b || Number.isNaN(a) || Number.isNaN(b)) {
    s.result.replaceChildren(el("p", { class: "muted", text: t("ui.models.compare.same") }));
    return;
  }
  const unmeasured = [a, b].filter((number) => measureStatus(ctx.info().models.find((card) => card.number === number)?.measure) === "none");
  if (unmeasured.length > 0) {  // no job is queued for a pair that cannot be compared: say what is missing
    s.result.replaceChildren(el("p", { class: "pick-reason", role: "status" }, t("ui.models.compare.not_measured", { count: unmeasured.length, versions: `m${unmeasured[0]}`, first: `m${unmeasured[0]}`, second: `m${unmeasured[1]}` }), " ", reserveLink()));
    return;
  }
  s.result.replaceChildren(workingStrip(null, null));
  await compare(s, mine);
}

/**
 * Ask the verdict of the pair, following the job of a comparison of boxes, and draw it.
 * @param {Object} s - the state of the panel.
 * @param {number} mine - the request number (a newer one wins).
 * @returns {Promise<void>} resolves when the verdict is drawn (or the reason it cannot be).
 */
async function compare(s, mine) {
  const { ctx } = s;
  try {
    const url = `${ctx.base}/models/compare?a=${s.a}&b=${s.b}`;
    let answer = await api(url, { quiet: true });
    if (mine === s.token && answer?.job) {
      answer = (await followCompare(s, answer.job, mine)) ? await api(url, { quiet: true }) : null;
    }
    if (mine === s.token && answer && !answer.job) {
      s.result.replaceChildren(drawVerdict(answer, ctx.families, ctx.info().models, ctx.project.classes, ctx.project.id));
      if (answer.verdict !== "not_enough_data") {  // with no verdict the groups have nothing to weigh either
        showCompareGroups(s.groups, s.a, s.b, s.asked);
      }
    }
  } catch (error) {
    if (mine === s.token) {
      showFailure(s, error);
    }
  }
}

/**
 * Pick the pair, draw the lists and compare.
 * @param {Object} s - the state of the panel.
 * @param {number} against - the version compared against (A).
 * @param {number} judged - the version judged (B).
 */
function setPair(s, against, judged) {
  s.a = against;
  s.b = judged;
  fill(s);
  change(s);
}

/**
 * Draw the panel again after the versions changed, keeping the pair when both still exist.
 * @param {Object} s - the state of the panel.
 */
function repaint(s) {
  const cards = s.ctx.info().models;
  s.element.hidden = cards.length < 2;
  const numbers = new Set(cards.map((card) => card.number));
  if (!numbers.has(s.a) || !numbers.has(s.b) || s.a === s.b) {
    [s.b, s.a] = [cards[0]?.number ?? null, cards[1]?.number ?? null];
  }
  fill(s);
  if (!s.element.hidden) {
    change(s);
  }
}

/**
 * Create the panel.
 * @param {Object} ctx - what the page knows (`base`, `families`, `info`, `project`).
 * @returns {{element: HTMLElement, repaint: Function, setPair: Function}} the panel, a function that draws it again
 *   (the versions changed) and one that picks the pair to compare (and compares).
 */
export function createComparePanel(ctx) {
  const s = createState(ctx);
  repaint(s);
  return { element: s.element, repaint: () => repaint(s), setPair: (against, judged) => setPair(s, against, judged) };
}
