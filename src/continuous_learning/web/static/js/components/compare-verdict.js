/**
 * The verdict of a comparison of two versions, drawn for its primary metric: the strip (Better, No clear difference,
 * Worse or Not enough data), the sentence, the numbers of both versions, n with its groups and the table of the
 * classes or sides behind the n; for boxes, separate objects and regions also the difference bar, the notices and the
 * recall at the saved thresholds. The verdict never promotes anything: the sentence says only a person does.
 * @module components/compare-verdict
 */

import { el, svg } from "../shell/dom.js";
import { formatDecimal, formatList, formatNumber } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { icon } from "../shell/icons.js";
import { classesBelowFloor, differenceScale, leftOutText, placeOnScale, signedRange, signedValue, similarText } from "../shell/measure.js";
import { readSetting, writeSetting } from "../shell/store.js";
import { plainScore } from "./evaluate-multi.js";
import { reserveLink } from "./reserve-link.js";
import { tile } from "./run-detail.js";
import { hiddenHead } from "./table-head.js";
import { versionName } from "./version-card.js";
import { VERDICT_TEXT } from "./verdict-text.js";

const VERDICT_HELP = {
  better: "ui.models.compare.help.better",
  no_clear_difference: "ui.models.compare.help.no_clear_difference",
  worse: "ui.models.compare.help.worse",
  not_enough_data: "ui.models.compare.help.not_enough_data",
};

/**
 * The words and fields of each comparison that lists the classes (boxes, separate objects and regions): the figure
 * of a side, what a class counts, and the texts that differ.
 */
const MEASURES = {
  map50: { side: "map50", count: "instances", metric: null, difference: "ui.models.compare.difference_boxes", sentence: "ui.models.compare.sentence_boxes", short: "ui.models.compare.short_boxes", note: "ui.models.compare.n_boxes_note", column: "ui.models.compare.boxes", few: "ui.models.compare.few_boxes", fewHelp: "ui.models.compare.few_boxes_help", blocked: "ui.models.compare.blocked" },
  mask_map50: { side: "map50", count: "instances", metric: "ui.models.compare.metric_mask_ap", difference: "ui.models.compare.difference_masks", sentence: "ui.models.compare.sentence_masks", short: "ui.models.compare.short_masks", note: "ui.models.compare.n_masks_note", column: "ui.models.compare.masks", few: "ui.models.compare.few_masks", fewHelp: "ui.models.compare.few_masks_help", blocked: "ui.models.compare.blocked_masks" },
  miou: { side: "miou", count: "pixels", metric: "ui.models.compare.metric_miou", difference: "ui.models.compare.difference_miou", sentence: "ui.models.compare.sentence_miou", short: "ui.models.compare.short_regions", note: "ui.models.compare.n_pixels_note", column: "ui.models.compare.pixels", few: "ui.models.compare.few_pixels", fewHelp: "ui.models.compare.few_pixels_help", blocked: "ui.models.compare.blocked" },
};

/** The name of each side of a comparison of the anomaly type. */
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
 * Draw the verdict strip: icon, word and, for boxes, why a verdict was held back. It is the status a screen reader
 * reads when a comparison comes in (the tiles and the tables below are read on demand).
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
  return el("div", { class: `compare-strip ${look.tone}`.trim(), role: "status", "data-verdict": result.verdict }, icon(look.icon), el("div", { class: "compare-strip-text" }, ...words));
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
 * Say what the McNemar test adds to the verdict of the macro-F1 interval. It counts right answers, not macro-F1, so
 * it agrees only when p < 0.05 and it favours the same version; otherwise it does not confirm the difference, or,
 * with no clear difference, it finds none either or a gap in right answers the interval does not show.
 * @param {string} verdict - the verdict of the interval (`better` means B is better than A).
 * @param {{b_only: number, a_only: number, p_value: number}} discordant - the images right for one version only.
 * @returns {string} the key of the sentence.
 */
export function mcnemarKey(verdict, discordant) {
  const found = discordant.p_value < 0.05;
  if (verdict === "better" || verdict === "worse") {
    const favoursB = discordant.b_only > discordant.a_only;
    return found && favoursB === (verdict === "better") ? "ui.models.compare.mcnemar_agrees" : "ui.models.compare.mcnemar_not_confirmed";
  }
  return found ? "ui.models.compare.mcnemar_only_test" : "ui.models.compare.mcnemar_none";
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
  return el("div", { class: "compare-result" }, verdictStrip(result), el("p", { class: "compare-help" }, text, " ", reserveLink()), table);
}

/**
 * Draw the verdict of a comparison of classification, one class per image or several (`multi_label`).
 * @param {Object} result - the answer of `GET .../models/compare` (`primary` is `macro_f1`).
 * @param {Array<Object>} families - the family catalogue (names of the two sides).
 * @param {Array<Object>} cards - the version cards (names of the two sides).
 * @param {Array<Object>} classes - the classes of the type.
 * @returns {HTMLElement} the verdict, the numbers of both sides and the classes behind the n.
 */
function drawClassVerdict(result, families, cards, classes) {
  const a = result.a.model;
  const b = result.b.model;
  const help = result.same_answers && result.verdict === "no_clear_difference" ? "ui.models.compare.help.same_answers" : VERDICT_HELP[result.verdict];
  const lines = [el("p", { class: "compare-help", text: t(help, { a: `m${a}`, b: `m${b}`, floor: result.floor }) })];
  if (result.difference) {
    lines.unshift(el("p", { class: "compare-difference" }, el("strong", { text: t("ui.models.compare.difference", { b: `m${b}`, a: `m${a}` }) }), el("span", { text: ` ${signedRange(result.difference)}` })));
  }
  const side = (item, card) => classSide(result, item, versionName(card, families));
  const cardOf = (number) => cards.find((card) => card.number === number) ?? { family: "" };
  const tiles = el("div", { class: "metrics" }, side(result.a, cardOf(a)), side(result.b, cardOf(b)), tile(t("ui.models.compare.n"), formatNumber(result.n), groupsNote(result)));
  const names = new Map(classes.map((item) => [item.id, item.name]));
  if (result.discordant) {
    const counts = t("ui.models.compare.mcnemar", { a: formatNumber(result.discordant.a_only), b: formatNumber(result.discordant.b_only), an: a, bn: b, p: pValueText(result.discordant.p_value) });
    lines.push(el("p", { class: "muted", text: `${counts} ${t(mcnemarKey(result.verdict, result.discordant))}` }));
  }
  const below = new Set(classesBelowFloor(result.classes, result.floor));
  const rows = result.classes.map((item) => el("tr", {}, el("td", { text: className(names, item.class) }), el("td", { class: "num", text: formatNumber(item.n) }), el("td", { text: below.has(item.class) ? t("ui.models.compare.below", { floor: result.floor }) : "" })));
  const table = el("details", { class: "run-params" }, el("summary", { text: t("ui.models.compare.classes") }), el("div", { class: "table-frame" }, el("table", { class: "table" }, el("caption", { class: "sr-only", text: t("ui.models.compare.classes") }), el("thead", {}, el("tr", {}, el("th", { scope: "col", text: t("ui.models.compare.class") }), el("th", { scope: "col", class: "num", text: t("ui.models.compare.images") }), hiddenHead())), el("tbody", {}, ...rows))));
  if (result.verdict === "not_enough_data") {
    return drawNoVerdict(result, VERDICT_HELP.not_enough_data, table);
  }
  const multi = result.multi_label ? el("p", { class: "muted", text: t("ui.models.compare.multi_note") }) : null;
  return el("div", { class: "compare-result" }, verdictStrip(result), ...lines, tiles, el("p", { class: "muted", text: t("ui.models.compare.n_note") }), multi, similarLine(result), el("p", { class: "muted", text: t("ui.models.compare.never") }), table);
}

/**
 * Draw the tile of one version in a comparison of classification: its macro-F1 with the interval and the accuracy,
 * or, for a multi-label pair, its plain macro-F1 with the micro-F1 and the exact match (that measure has no
 * intervals).
 * @param {Object} result - the comparison (`multi_label` for a pair of multi-label versions).
 * @param {Object} item - the side (`model`, `macro_f1`, `accuracy` or `micro_f1` and `subset_accuracy`).
 * @param {string} name - the name of the version.
 * @returns {HTMLElement} the tile.
 */
function classSide(result, item, name) {
  const label = `m${item.model} · ${t("ui.evaluate.macro")}`;
  if (result.multi_label) {
    return tile(label, plainScore(item.macro_f1), `${t("ui.evaluate.multi.micro")} ${plainScore(item.micro_f1)} · ${t("ui.evaluate.multi.subset")} ${plainScore(item.subset_accuracy)} · ${name}`);
  }
  if (!item.macro_f1 || !item.accuracy) {
    return tile(label, "–", name);
  }
  return tile(label, formatDecimal(item.macro_f1.value), `${t("ui.models.measure.interval", { low: formatDecimal(item.macro_f1.low), high: formatDecimal(item.macro_f1.high) })} · ${t("ui.evaluate.accuracy")} ${formatDecimal(item.accuracy.value)} · ${name}`);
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
  const tiles = el("div", { class: "metrics" }, side(result.a), side(result.b), tile(t("ui.models.compare.n"), formatNumber(result.n), groupsNote(result)));
  const rows = result.sides.map((item) => el("tr", {}, el("td", { text: t(SIDE_TEXT[item.side]) }), el("td", { class: "num", text: formatNumber(item.n) }), el("td", { text: item.n < result.floor ? t("ui.models.compare.below", { floor: result.floor }) : "" })));
  const table = el("details", { class: "run-params" }, el("summary", { text: t("ui.models.compare.sides") }), el("div", { class: "table-frame" }, el("table", { class: "table" }, el("caption", { class: "sr-only", text: t("ui.models.compare.sides") }), el("thead", {}, el("tr", {}, el("th", { scope: "col", text: t("ui.models.compare.side") }), el("th", { scope: "col", class: "num", text: t("ui.models.compare.images") }), hiddenHead())), el("tbody", {}, ...rows))));
  if (result.verdict === "not_enough_data") {
    return drawNoVerdict(result, help, table);
  }
  return el("div", { class: "compare-result" }, verdictStrip(result), ...lines, tiles, el("p", { class: "muted", text: t("ui.models.compare.n_note") }), similarLine(result), el("p", { class: "muted", text: t("ui.models.compare.never") }), table);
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
 * Say how many near-duplicate groups the comparison drew from; that each image is its own group when the groups of the
 * project were never computed, or when none of the images compared has a near duplicate (in both cases a count of
 * groups would read as if groups had been found).
 * @param {Object} result - the comparison (`n` is a number, or `{images}` for boxes and masks).
 * @returns {string} the note.
 */
function groupsNote(result) {
  if (result.groups_computed === false) {
    return t("ui.models.compare.groups_each_image");
  }
  const images = typeof result.n === "number" ? result.n : result.n?.images;
  if (result.groups === images) {
    return t("ui.models.compare.groups_all_alone");
  }
  return t("ui.models.compare.groups", { groups: formatNumber(result.groups) });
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
  const tiles = el("div", { class: "metrics compare-tiles" }, side(result.a), side(result.b), tile(t("ui.models.compare.n"), formatNumber(result.n.images), `${t(words.note, { count: formatNumber(result.n[words.count]) })} · ${groupsNote(result)}`));
  parts.push(el("div", { class: "compare-columns" }, tiles, differenceCard(result, scale)));
  parts.push(similarLine(result), leftOutLine(result));
  parts.push(el("p", { class: "muted compare-line", text: t("ui.models.compare.never") }));
  parts.push(boxClassTable(result, names, scale));
  return el("div", { class: "compare-result compare-boxes" }, ...parts);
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
export function drawVerdict(result, families, cards, classes, projectId = "") {
  if (result.primary in MEASURES) {
    return drawBoxVerdict(result, families, cards, classes, projectId);
  }
  if (result.primary === "auroc") {
    return drawAnomalyVerdict(result, families, cards);
  }
  return drawClassVerdict(result, families, cards, classes);
}
