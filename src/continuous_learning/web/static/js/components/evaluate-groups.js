/**
 * The "By group" section of Evaluate: the measure of the version shown split by tag, by import batch or, for boxes
 * and masks, by object size (small, medium, large, with the cut-offs written), from what the version kept (no model
 * runs). Each group says its n and the metric of the type with its interval, styled like the table per class: "Not
 * enough data" below the floor and no number, and a mark on a group much worse than the rest (the two intervals do
 * not overlap). A much worse group gets one plain sentence and a "Show the errors" link that opens Data on the images
 * of that group, kept to measure, the version got wrong (`?ids=`). A version of regions, or one that kept no
 * answers, says why it cannot be split. Groups that are the classes again (each group one class, each class one
 * group, as an import folder per class) say so in one line instead of a table that repeats the measure. Tag is
 * offered only in a project whose images have tags.
 * @module components/evaluate-groups
 */

import { api, errorText } from "../shell/api.js";
import { el } from "../shell/dom.js";
import { formatNumber, formatPercent } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { rangeText, setDiffersText, waitingKey } from "../shell/measure.js";
import { projectHref } from "../shell/routes.js";
import { isObjectType } from "../shell/types.js";
import { IDS_KEY, IDS_MAX } from "./ids-chip.js";
import { listTags } from "./image-tags.js";
import { reserveLink } from "./reserve-link.js";

/** The name of the metric of each type, as the groups answer names it. */
const METRICS = { macro_f1: "ui.evaluate.macro", map50: "ui.evaluate.box.map", mask_map50: "ui.evaluate.mask.map", auroc: "ui.models.compare.auroc" };

/** The name of each grouping in the selector. */
const GROUPINGS = { tag: "ui.evaluate.groups.by.tag", batch: "ui.evaluate.groups.by.batch", size: "ui.evaluate.groups.by.size" };

/** The name of each object size. */
const SIZES = { small: "ui.evaluate.groups.size.small", medium: "ui.evaluate.groups.size.medium", large: "ui.evaluate.groups.size.large" };

/** The reasons a measure cannot be split, each with its sentence. */
/** The reasons By group is not available whatever the grouping: the Group by buttons are hidden then. */
const WHOLE_REASONS = new Set(["output", "answers_not_kept", "measure_not_kept", "type"]);
const REASONS = { output: "ui.evaluate.groups.unavailable.output", answers_not_kept: "ui.evaluate.groups.unavailable.answers", measure_not_kept: "ui.evaluate.groups.unavailable.measure", type: "ui.evaluate.groups.unavailable.type", size: "ui.evaluate.groups.unavailable.size" };

/**
 * Give the groupings a type offers, in the order of the selector.
 * @param {string} type - the annotation type.
 * @returns {string[]} `tag` and `batch`, and `size` for boxes and masks.
 */
export function groupingsOf(type) {
  return isObjectType(type) ? ["tag", "batch", "size"] : ["tag", "batch"];
}

/**
 * Offer the Tag grouping only in a project whose images have tags: without any, it is one group of every image. The
 * button leaves the selector at once and comes back first once the tags are read. A selector left with one grouping
 * is shown as plain text.
 * @param {HTMLButtonElement[]} buttons - the buttons of the selector (`data-by`).
 * @param {string} projectId - the project.
 * @returns {Promise<void>} settles when the tags were read (a failed read leaves Tag out).
 */
export async function offerTagWhenTagged(buttons, projectId) {
  const tag = buttons.find((button) => button.dataset.by === "tag");
  const row = tag?.parentElement;
  if (!tag || !row) {
    return;
  }
  tag.remove();
  const tags = await listTags(projectId).catch(() => null);
  if ((tags?.length ?? 0) > 0) {
    row.prepend(tag);
  }
  const only = buttons.filter((button) => button.parentElement === row);
  if (only.length === 1) {
    row.hidden = true;  // one choice is no choice: say it as plain text
    row.after(el("span", { class: "muted", text: only[0].textContent }));
  }
}

/**
 * Name a group.
 * @param {string|null} group - the tag, the folder of the import or the size; null for the images without a tag.
 * @param {string} by - `tag`, `batch` or `size`.
 * @returns {string} the name shown.
 */
export function groupName(group, by) {
  if (by === "size") {
    return SIZES[group] ? t(SIZES[group]) : String(group);
  }
  if (group === null || group === "") {
    return t(by === "tag" ? "ui.evaluate.groups.untagged" : "ui.evaluate.groups.no_batch");
  }
  return group;
}

/**
 * Write a share of the image as a percentage that keeps its small digits (0.33%, never 0%).
 * @param {number} share - the share, from 0 to 1.
 * @returns {string} for example "0.33%".
 */
export function shareText(share) {
  return formatPercent(share, 2);
}

/**
 * Write the cut-offs of the object sizes.
 * @param {{small_below: number, large_from: number}} sizes - the cut-offs as shares of the image.
 * @returns {string} the sentence.
 */
export function cutsText(sizes) {
  return t("ui.evaluate.groups.cuts", { small: shareText(sizes.small_below), large: shareText(sizes.large_from) });
}

/**
 * Choose the note of a row: why it has no number (the group, or the whole measure, below its floor), or that it is
 * much worse than the rest.
 * @param {Object} row - a group (`status`, `reason`, `much_worse`, `one_side`).
 * @param {string} metric - the metric of the answer (`auroc` has a floor per side, the others per class).
 * @returns {string|null} the key of the note, or null for a plain row.
 */
export function noteKey(row, metric) {
  if (row.reason === "whole") {
    return "ui.evaluate.groups.short_whole";
  }
  if (row.status === "not_enough_data") {
    if (row.one_side) {
      return "ui.evaluate.groups.one_side";  // no defect image to rank in this group
    }
    return metric === "auroc" ? "ui.evaluate.groups.short_side" : "ui.evaluate.groups.short";
  }
  if (row.status === "none") {
    return "ui.evaluate.groups.nothing";
  }
  return row.much_worse ? "ui.evaluate.groups.much_worse" : null;
}

/**
 * Draw the line under the name of an anomaly group of defect images only: its AUROC ranks them against every Normal
 * image kept to measure, which are in other groups.
 * @param {Object} row - a group (`vs_normal`).
 * @returns {HTMLElement|null} the line, or null for any other group.
 */
export function sideLine(row) {
  return row.vs_normal ? el("span", { class: "group-side", text: t("ui.evaluate.groups.vs_normal") }) : null;
}

/**
 * Write the number of a group: its metric with the interval, or the recall of its single class with a word that says so.
 * @param {Object|undefined} value - `{value, low, high}`, or nothing without a number.
 * @param {string|undefined} valueOf - `recall` for a group of one class.
 * @returns {string} the text, or a dash.
 */
export function groupValueText(value, valueOf) {
  if (!value) {
    return "–";
  }
  return valueOf === "recall" ? `${rangeText(value)} ${t("ui.evaluate.groups.one_class")}` : rangeText(value);
}

/**
 * Tell whether every group with a number holds one class: the table then says once that each number is a recall, and
 * its cells show the number alone.
 * @param {Array<Object>} groups - the rows (`status`, `value_of`).
 * @returns {boolean} true when at least one group has a number and every such group is of one class.
 */
export function oneClassEach(groups) {
  const measured = groups.filter((row) => row.status === "measured");
  return measured.length > 0 && measured.every((row) => row.value_of === "recall");
}

/**
 * Say once that each number is the recall of the class of its group, when every group with a number is of one class.
 * @param {Array<Object>} groups - the rows.
 * @returns {HTMLElement|null} the line, or null when a group of several classes has a number.
 */
export function oneClassLine(groups) {
  return oneClassEach(groups) ? el("p", { class: "muted", text: t("ui.evaluate.groups.one_class_all") }) : null;
}

/**
 * Draw the line of a table with no number: the whole measure below its floor, or every group below it.
 * @param {Array<Object>} groups - the rows.
 * @returns {HTMLElement} the line.
 */
export function shortLine(groups) {
  const whole = groups.some((row) => row.reason === "whole");
  return el("p", { class: "muted" }, t(whole ? "ui.evaluate.groups.whole_short" : "ui.evaluate.groups.all_short"), " ", reserveLink());
}

/**
 * Give the address of Data on the images of a group the version got wrong.
 * @param {string} projectId - the project.
 * @param {Object} row - a much worse group (`error_ids`).
 * @returns {string|null} the address, or null when no image of the group is wrong.
 */
export function errorsHref(projectId, row) {
  const ids = (row.error_ids ?? []).slice(0, IDS_MAX);
  return ids.length === 0 ? null : projectHref(projectId, "data", null, null, { [IDS_KEY]: ids.join(",") });
}

/**
 * Say why the measure could not be split.
 * @param {Object} error - the error of the call.
 * @returns {string} the sentence.
 */
export function groupsErrorText(error) {
  if (error?.code === "groups_not_available") {
    return t(REASONS[error.params?.reason] ?? REASONS.type);
  }
  return errorText(error);
}

/**
 * Draw the note of a row: "Not enough data" with a dashed ring, or "Much worse" with a down triangle.
 * @param {Object} row - a group.
 * @param {Object} answer - the groups answer (`metric`, `floor`).
 * @returns {HTMLElement|null} the note, or null for a plain row.
 */
function groupNote(row, answer) {
  const key = noteKey(row, answer.metric);
  const short = row.status !== "measured";
  return key === null ? null : el("span", { class: short ? "short-cell" : "group-worse" }, el("span", { class: short ? "ring-dashed" : "group-worse-mark", "aria-hidden": "true" }), el("span", { text: t(key, { floor: answer.floor }) }));
}

/**
 * Draw one row of the table. The note has its own column from 640 px and sits under the name of the group on a phone
 * (CSS shows one of the two).
 * @param {Object} row - a group.
 * @param {Object} answer - the groups answer (`by`, `metric`, `unit`, `floor`).
 * @param {boolean} noted - whether the table has a note column (a row of the table has a note).
 * @param {boolean} each - every group with a number is of one class (said once, not in each cell).
 * @returns {HTMLElement} the row.
 */
function groupRow(row, answer, noted, each) {
  const value = row[answer.metric];
  const name = el("span", { class: "group-name", text: groupName(row.group, answer.by) });
  const below = groupNote(row, answer);
  return el("tr", {}, el("th", { scope: "row" }, name, sideLine(row), below ? el("span", { class: "group-note-under" }, below) : null), answer.by === "size" ? null : el("td", { class: "num", text: formatNumber(row.images) }), answer.unit === "objects" ? el("td", { class: "num", text: formatNumber(row.n) }) : null, el("td", { class: "num group-value", text: groupValueText(value, each ? null : row.value_of) }), noted ? el("td", { class: "group-note" }, groupNote(row, answer)) : null);
}

/**
 * Draw the table of the groups.
 * @param {Object} answer - the groups answer.
 * @returns {HTMLElement} the table in its frame.
 */
function groupTable(answer) {
  // every size is counted on all the images measured, so a size group shows its objects only
  const head = ["ui.evaluate.groups.group", ...(answer.by === "size" ? [] : ["ui.evaluate.images"]), ...(answer.unit === "objects" ? ["ui.evaluate.groups.objects"] : []), oneClassEach(answer.groups) ? "ui.evaluate.recall" : METRICS[answer.metric]];
  const cells = head.map((key, index) => el("th", { scope: "col", class: index === 0 ? null : "num", text: t(key) }));
  const noted = answer.groups.some((row) => noteKey(row, answer.metric) !== null);
  const each = oneClassEach(answer.groups);
  const note = noted ? el("th", { scope: "col", class: "group-note" }, el("span", { class: "sr-only", text: t("ui.evaluate.groups.note") })) : null;
  return el("div", { class: "table-frame" }, el("table", { class: "table groups-table" }, el("caption", { class: "sr-only", text: t("ui.evaluate.groups.caption") }), el("thead", {}, el("tr", {}, ...cells, note)), el("tbody", {}, ...answer.groups.map((row) => groupRow(row, answer, noted, each)))));
}

/**
 * Draw the sentence of a much worse group, with its link to the errors.
 * @param {Object} row - a much worse group.
 * @param {Object} answer - the groups answer.
 * @param {string} projectId - the project.
 * @returns {HTMLElement} the paragraph.
 */
function worseLine(row, answer, projectId) {
  const metric = row.value_of === "recall" ? t("ui.evaluate.recall") : t(METRICS[answer.metric]);
  const words = { group: groupName(row.group, answer.by), metric, value: rangeText(row[answer.metric]), rest: rangeText(row.rest) };
  const href = errorsHref(projectId, row);
  const errors = row.errors ?? 0;
  const more = errors > IDS_MAX ? el("span", { class: "muted", text: t("ui.evaluate.groups.first", { shown: formatNumber(IDS_MAX) }) }) : null;
  const link = href ? el("a", { class: "btn btn-secondary btn-sm groups-errors", href, text: t("ui.evaluate.groups.errors", { count: errors, shown: formatNumber(errors) }) }) : el("span", { class: "muted", text: t("ui.evaluate.groups.no_errors") });
  return el("div", { class: "groups-worse", role: "note" }, el("p", { text: t("ui.evaluate.groups.worse", words) }), el("div", { class: "groups-worse-actions" }, link, more));
}

/**
 * Draw the groups of a version.
 * @param {Object} answer - `GET .../models/{n}/groups`.
 * @param {string} projectId - the project.
 * @param {Object|null} [measure] - the measure of the card: a note says when it counts other images.
 * @param {string[]} [changed] - `measure_not_comparable` of the card: why it counts other images.
 * @returns {Array<HTMLElement>} the line with n, the cut-offs, the table and the sentences of the much worse groups
 *   (the line with n and one sentence when the groups are the classes again).
 */
export function drawGroups(answer, projectId, measure = null, changed = []) {
  const differs = answer.metric === "macro_f1" ? setDiffersText(measure, answer.measured, changed) : "";  // a card of classification counts images
  const measured = el("p", { class: "muted", text: [t("ui.evaluate.groups.measured", { count: answer.measured, shown: formatNumber(answer.measured) }), differs].filter(Boolean).join(" ") });
  if (answer.groups.length === 0) {
    return [measured, el("p", { class: "muted", text: t("ui.evaluate.groups.none") })];
  }
  if (answer.same_as_classes) {
    return [measured, el("p", { class: "muted", text: t("ui.evaluate.groups.same_as_classes") })];
  }
  const cuts = answer.sizes ? el("p", { class: "muted", text: cutsText(answer.sizes) }) : null;
  const overlap = answer.by === "tag" ? el("p", { class: "muted", text: t("ui.evaluate.groups.overlap") }) : null;
  const worse = answer.groups.filter((row) => row.much_worse).map((row) => worseLine(row, answer, projectId));
  const anyMeasured = answer.groups.some((row) => row.status === "measured");
  const whole = answer.groups.length === 1 && answer.groups[0].images === answer.measured;  // no rest to compare with
  const calm = worse.length === 0 && anyMeasured ? el("p", { class: "muted", text: t(whole ? "ui.evaluate.groups.one_group" : "ui.evaluate.groups.none_worse") }) : null;
  const short = anyMeasured ? null : shortLine(answer.groups);
  return [measured, oneClassLine(answer.groups), cuts, groupTable(answer), overlap, ...worse, calm, short].filter(Boolean);
}

/**
 * Read and draw the groups of the version and grouping chosen; an answer is kept, so going back is instant.
 * @param {Object} s - the state of the section.
 */
async function loadGroups(s) {
  if (s.number === null) {
    return;
  }
  if (s.waiting) {
    s.picker.hidden = true;  // nothing to split yet: no buttons that do nothing
    s.body.replaceChildren(el("p", { class: "muted", text: t(s.waiting) }));
    return;
  }
  const key = `${s.number}:${s.by}`;
  const token = ++s.token;
  if (!s.cache.has(key)) {
    s.body.setAttribute("aria-busy", "true");
    s.body.replaceChildren(el("p", { class: "muted", text: t("ui.loading") }));
  }
  try {
    const answer = s.cache.get(key) ?? await api(`${s.base}/models/${s.number}/groups?by=${s.by}`, { quiet: true });
    s.cache.set(key, answer);
    if (token === s.token) {
      s.picker.hidden = false;
      s.body.replaceChildren(...drawGroups(answer, s.projectId, s.measure, s.changed));
    }
  } catch (error) {
    if (token === s.token) {
      s.picker.hidden = error?.code === "groups_not_available" && WHOLE_REASONS.has(error.params?.reason);
      s.body.replaceChildren(el("p", { class: "notice-inline", role: "status", text: groupsErrorText(error) }));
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
  loadGroups(s);
}

/**
 * Create the section; it draws nothing until `showGroups` names a version.
 * @param {Object} project - the project with the annotation type worked on.
 * @param {string} base - the address of the type in the API.
 * @returns {Object} the state: `element` is the section.
 */
export function createGroups(project, base) {
  const s = { projectId: project.id, base, by: "batch", number: null, waiting: null, cache: new Map(), token: 0 };
  s.buttons = groupingsOf(project.type).map((by) => el("button", { type: "button", "data-by": by, "aria-pressed": String(by === s.by), text: t(GROUPINGS[by]), onclick: () => pickGrouping(s, by) }));
  s.body = el("div", { class: "groups-body", "aria-live": "polite" });
  s.picker = el("div", { class: "field" }, el("span", { class: "field-label", id: "evaluate-groups-by", text: t("ui.evaluate.groups.by_label") }), el("div", { class: "segmented", role: "group", "aria-labelledby": "evaluate-groups-by" }, ...s.buttons));
  const head = el("div", { class: "eval-head" }, el("div", {}, el("h2", { id: "evaluate-groups-title", text: t("ui.evaluate.groups.title") }), el("p", { class: "muted", text: t("ui.evaluate.groups.intro") })), s.picker);
  s.element = el("section", { class: "models-section evaluate-groups", "aria-labelledby": "evaluate-groups-title" }, head, s.body);
  offerTagWhenTagged(s.buttons, project.id);
  return s;
}

/**
 * Show the groups of a version.
 * @param {Object} s - the state of the section.
 * @param {Object} card - the version card.
 */
export function showGroups(s, card) {
  s.number = card.number;
  s.measure = card.measure ?? null;
  s.changed = card.measure_not_comparable ?? [];
  s.waiting = card.output === "region_probs" ? null : waitingKey(card.measure, "ui.evaluate.groups.not_measured");
  s.picker.hidden = card.output === "region_probs";  // a version of regions cannot be split: no buttons that do nothing
  loadGroups(s);
}
