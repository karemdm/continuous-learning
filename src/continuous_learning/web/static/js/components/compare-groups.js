/**
 * Compare by group, under the verdict of Models > Compare.
 *
 * The two versions of the pair are measured group by group (tag, import batch and, for boxes and masks, object size)
 * on the images both answered, from what they kept: no model runs. Each group shows the metric of A and of B with its
 * interval and whether B is better, worse or about the same there (by the paired difference B - A, as the verdict).
 * Tag is offered only in a project whose images have tags.
 *
 * @module components/compare-groups
 */

import { api } from "../shell/api.js";
import { el } from "../shell/dom.js";
import { formatNumber } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { rangeText } from "../shell/measure.js";
import { cutsText, groupName, groupingsOf, groupsErrorText, noteKey, offerTagWhenTagged, oneClassEach, oneClassLine, shortLine, sideLine } from "./evaluate-groups.js";

/** The name of each metric. */
const METRICS = { macro_f1: "ui.evaluate.macro", map50: "ui.evaluate.box.map", mask_map50: "ui.evaluate.mask.map", auroc: "ui.models.compare.auroc" };

/** The label of each grouping. */
const GROUPINGS = { tag: "ui.evaluate.groups.by.tag", batch: "ui.evaluate.groups.by.batch", size: "ui.evaluate.groups.by.size" };

/** The note of each change of B against A, with the class of its mark. */
const CHANGES = {
  better: { key: "ui.models.compare.groups.better", tone: "group-better" },
  worse: { key: "ui.models.compare.groups.worse", tone: "group-worse" },
  no_clear_difference: { key: "ui.models.compare.groups.same", tone: "group-same" },
};

/**
 * Choose the note of a row: why it has no number, or how B does against A.
 * @param {Object} row - a group (`status`, `change`, `one_side`).
 * @param {string} metric - the metric of the answer.
 * @returns {{key: string, tone: string}|null} the key of the note and its tone, or null for none.
 */
export function changeNote(row, metric) {
  if (row.status !== "measured") {
    const key = noteKey(row, metric);
    return key === null ? null : { key, tone: "short-cell" };
  }
  return CHANGES[row.change] ?? null;
}

/**
 * Draw the note of a row.
 * @param {Object} row - a group.
 * @param {Object} answer - the answer (`metric`, `floor`, `b`).
 * @returns {HTMLElement|null} the note, or null for none.
 */
function changeCell(row, answer) {
  const note = changeNote(row, answer.metric);
  if (note === null) {
    return null;
  }
  const mark = note.tone === "short-cell" ? "ring-dashed" : `${note.tone}-mark`;
  return el("span", { class: note.tone }, el("span", { class: mark, "aria-hidden": "true" }), el("span", { text: t(note.key, { floor: answer.floor, version: `m${answer.b}` }) }));
}

/**
 * Draw the cell of one version: its metric with the interval, or a dash.
 * @param {Object|undefined} value - `{value, low, high}`, or nothing without a number.
 * @param {string|undefined} valueOf - `recall` for a group of one class (the value is its recall).
 * @returns {HTMLElement} the cell: the value, then its interval.
 */
function sideCell(value, valueOf) {
  if (!value) {
    return el("td", { class: "num group-value", text: "–" });
  }
  // the value and its interval never break inside, so a phone puts the interval under the value
  const [number, ...interval] = rangeText(value).split(" ");
  const one = valueOf === "recall" ? el("span", { class: "muted", text: ` ${t("ui.evaluate.groups.one_class")}` }) : null;
  return el("td", { class: "num group-value" }, el("span", { text: number }), " ", el("span", { text: interval.join(" ") }), one);
}

/**
 * Draw one row: the group, its images (and objects), A and B with their intervals, and the note.
 * @param {Object} row - a group.
 * @param {Object} answer - the answer.
 * @param {boolean} each - every group with a number is of one class (said once, not in each cell).
 * @returns {HTMLElement} the row.
 */
function changeRow(row, answer, each) {
  const below = changeCell(row, answer);
  const name = el("th", { scope: "row" }, el("span", { class: "group-name", text: groupName(row.group, answer.by) }), sideLine(row), below ? el("span", { class: "group-note-under" }, below) : null);
  const images = answer.by === "size" ? null : el("td", { class: "num", text: formatNumber(row.images) });
  const objects = answer.unit === "objects" ? el("td", { class: "num", text: formatNumber(row.n) }) : null;
  return el("tr", {}, name, images, objects, sideCell(row.a, each ? null : row.value_of), sideCell(row.b, each ? null : row.value_of), el("td", { class: "group-note" }, changeCell(row, answer)));
}

/**
 * Draw the table of the groups.
 * @param {Object} answer - the answer.
 * @returns {HTMLElement} the table in its frame.
 */
function changeTable(answer) {
  const head = [t("ui.evaluate.groups.group"), ...(answer.by === "size" ? [] : [t("ui.evaluate.images")]), ...(answer.unit === "objects" ? [t("ui.evaluate.groups.objects")] : []), `m${answer.a}`, `m${answer.b}`];
  const cells = head.map((text, index) => el("th", { scope: "col", class: index === 0 ? null : "num", text }));
  const each = oneClassEach(answer.groups);
  const note = el("th", { scope: "col", class: "group-note" }, el("span", { class: "sr-only", text: t("ui.evaluate.groups.note") }));
  return el("div", { class: "table-frame" }, el("table", { class: "table groups-table" }, el("caption", { class: "sr-only", text: t("ui.models.compare.groups.caption", { metric: t(each ? "ui.evaluate.recall" : METRICS[answer.metric]) }) }), el("thead", {}, el("tr", {}, ...cells, note)), el("tbody", {}, ...answer.groups.map((row) => changeRow(row, answer, each)))));
}

/**
 * Write the line under the table: which groups changed, or that none did.
 * @param {Object} answer - the answer.
 * @returns {HTMLElement|null} the line, or null when no group has a number.
 */
function summaryLine(answer) {
  const measured = answer.groups.filter((row) => row.status === "measured");
  if (measured.length === 0) {
    return shortLine(answer.groups);
  }
  const changed = measured.filter((row) => row.change !== "no_clear_difference");
  return changed.length > 0 ? null : el("p", { class: "muted", text: t("ui.models.compare.groups.none_changed") });
}

/**
 * Draw the comparison by group.
 * @param {Object} answer - `GET .../models/compare/groups`.
 * @returns {Array<HTMLElement>} the line with n and the metric, the cut-offs, the table and the summary.
 */
function drawCompareGroups(answer) {
  const metric = oneClassEach(answer.groups) ? "ui.evaluate.recall" : METRICS[answer.metric];
  const words = { count: answer.measured, shown: formatNumber(answer.measured), metric: t(metric) };
  const measured = el("p", { class: "muted", text: t("ui.models.compare.groups.measured", words) });
  if (answer.groups.length === 0) {
    return [measured, el("p", { class: "muted", text: t("ui.models.compare.groups.none") })];
  }
  const cuts = answer.sizes ? el("p", { class: "muted", text: cutsText(answer.sizes) }) : null;
  const overlap = answer.by === "tag" ? el("p", { class: "muted", text: t("ui.evaluate.groups.overlap") }) : null;
  return [measured, oneClassLine(answer.groups), cuts, changeTable(answer), overlap, summaryLine(answer)].filter(Boolean);
}

/**
 * Say why the pair could not be split.
 * @param {Object} error - the error of the call.
 * @returns {string} the sentence.
 */
export function compareGroupsErrorText(error) {
  const reason = error?.code === "groups_not_available" ? error.params?.reason : null;
  const own = { answers_not_kept: "ui.models.compare.groups.unavailable_answers", measure_not_kept: "ui.models.compare.groups.unavailable_measure" }[reason];
  return own ? t(own) : groupsErrorText(error);
}

/**
 * Read and draw the groups of the pair and grouping chosen; an answer is kept, so going back is instant.
 * @param {Object} s - the state of the section.
 */
async function loadPair(s) {
  if (s.pair === null) {
    return;
  }
  const key = `${s.stamp}:${s.by}`;
  const token = ++s.token;
  if (!s.cache.has(key)) {
    s.body.setAttribute("aria-busy", "true");
    s.body.replaceChildren(el("p", { class: "muted", text: t("ui.loading") }));
  }
  try {
    const answer = s.cache.get(key) ?? await api(`${s.base}/models/compare/groups?a=${s.pair[0]}&b=${s.pair[1]}&by=${s.by}`, { quiet: true });
    s.cache.set(key, answer);
    if (token === s.token) {
      s.body.replaceChildren(...drawCompareGroups(answer));
    }
  } catch (error) {
    if (token === s.token) {
      s.body.replaceChildren(el("p", { class: "notice-inline", role: "status", text: compareGroupsErrorText(error) }));
    }
  } finally {
    if (token === s.token) {
      s.body.removeAttribute("aria-busy");
    }
  }
}

/**
 * Choose a grouping.
 * @param {Object} s - the state of the section.
 * @param {string} by - `tag`, `batch` or `size`.
 */
function pickGrouping(s, by) {
  s.by = by;
  for (const button of s.buttons) {
    button.setAttribute("aria-pressed", String(button.dataset.by === by));
  }
  loadPair(s);
}

/**
 * Create the section, hidden until `showCompareGroups` names a pair.
 * @param {Object} project - the project with the annotation type worked on.
 * @param {string} base - the address of the type in the API.
 * @returns {Object} the state: `element` is the section.
 */
export function createCompareGroups(project, base) {
  const s = { base, by: "batch", pair: null, stamp: "", cache: new Map(), token: 0 };
  s.buttons = groupingsOf(project.type).map((by) => el("button", { type: "button", "data-by": by, "aria-pressed": String(by === s.by), text: t(GROUPINGS[by]), onclick: () => pickGrouping(s, by) }));
  s.body = el("div", { class: "groups-body", "aria-live": "polite" });
  const picker = el("div", { class: "field" }, el("span", { class: "field-label", id: "compare-groups-by", text: t("ui.evaluate.groups.by_label") }), el("div", { class: "segmented", role: "group", "aria-labelledby": "compare-groups-by" }, ...s.buttons));
  const head = el("div", { class: "eval-head" }, el("div", {}, el("h3", { id: "compare-groups-title", text: t("ui.models.compare.groups.title") }), el("p", { class: "muted", text: t("ui.models.compare.groups.intro") })), picker);
  s.element = el("div", { class: "compare-groups", role: "region", "aria-labelledby": "compare-groups-title", hidden: true }, head, s.body);
  offerTagWhenTagged(s.buttons, project.id);
  return s;
}

/**
 * Show the groups of a pair.
 * @param {Object} s - the state of the section.
 * @param {number} a - the version compared against.
 * @param {number} b - the version judged.
 * @param {string} stamp - names the pair and the measures of the versions (a new one reads again).
 */
export function showCompareGroups(s, a, b, stamp) {
  s.pair = [a, b];
  s.stamp = stamp;
  s.element.hidden = false;
  loadPair(s);
}

/**
 * Hide the section (the pair cannot be compared).
 * @param {Object} s - the state of the section.
 */
export function hideCompareGroups(s) {
  s.pair = null;
  s.token += 1;
  s.element.hidden = true;
}
