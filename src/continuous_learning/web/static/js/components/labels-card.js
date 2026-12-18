/**
 * The card "Labels" of Overview: what a person labeled, what the model suggests (per level) and what is left to
 * label, as separate numbers that are never added, each with a link to the same view in Data or Label; then the
 * rows of the flags and checks (`mark-links.js`). A type of boxes has no review counts here: its card shows the images
 * with Likely boxes waiting for review (when there are some) and those rows, and none at all while nothing waits.
 * @module components/labels-card
 */

import { api } from "../shell/api.js";
import { sectionHref } from "../shell/current-project.js";
import { el } from "../shell/dom.js";
import { formatNumber } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { icon } from "../shell/icons.js";
import { requestFilter, requestReview } from "../shell/image-filter.js";
import { BOX_TYPES, typePath } from "../shell/types.js";
import { LEVEL_ICONS, levelText } from "./provenance-chip.js";

/**
 * Build one row of the card "Labels": a marker cell (the sample of the chip, empty for none), the name, the count and
 * its links, laid out by a four-column grid so the rows line up.
 * @param {string} kind - `person`, `suggestion` or `none` (the sample drawn in the marker column; none leaves it empty).
 * @param {string} name - the name of the count.
 * @param {number} count - the count of images.
 * @param {{text: string, onClick: Function}|Array<{text: string, onClick: Function}>} links - the link to the view of
 *   these images, or several (side by side, wrapping on a narrow card); none is drawn when the count is 0 (it would
 *   open an empty list).
 * @returns {HTMLElement} the row.
 */
export function labelsRow(kind, name, count, links) {
  const sample = {
    person: el("span", { class: "person-chip is-mini is-sample", style: "--c: var(--text-2); --on-c: var(--surface)", "aria-hidden": "true" }, el("span", { class: "person-glyph" }, icon("person"))),
    suggestion: el("span", { class: "suggest-chip is-mini is-likely is-sample", "aria-hidden": "true" }, el("span", { class: "suggest-level" }, el("span", { class: "suggest-icon" }, icon("check")))),
    none: null,
  }[kind];
  return el(
    "div",
    { class: "labels-row" },
    el("dt", { class: "labels-name" }, el("span", { class: "labels-marker" }, sample), el("span", { class: "labels-label", text: name })),
    el("dd", { class: "labels-count num", text: formatNumber(count) }),
    el("dd", { class: "labels-link" }, ...(count > 0 ? [links].flat() : []).map((link) => el("button", { type: "button", class: "btn btn-link btn-sm", text: link.text, onclick: link.onClick }))),
  );
}

/**
 * Open the grid of Data on a kind of images.
 * @param {string} projectId - the project.
 * @param {string} kind - `labeled` or `to_label`.
 */
function toData(projectId, kind) {
  requestFilter(projectId, { kind, classIds: [] });
  window.location.hash = sectionHref("data");
}

/**
 * Open Label on the suggestions to review.
 * @param {string} projectId - the project.
 */
function toReview(projectId) {
  requestReview(projectId, { segment: "review", level: null, includeReference: false });
  window.location.hash = sectionHref("label");
}

/**
 * Build the rows of the review counts: labeled by a person (and accepted in batch), the suggestions with their
 * levels, and to label.
 * @param {Object} review - the `suggestions` block of the summary.
 * @param {string} projectId - the project (for the links).
 * @returns {HTMLElement[]} the rows.
 */
function reviewRows(review, projectId) {
  const levels = ["likely", "uncertain", "dont_know"].map((level) =>
    el("span", { class: `labels-level is-${level}` }, el("span", { class: "suggest-icon", "aria-hidden": "true" }, icon(LEVEL_ICONS[level])), el("span", { text: `${levelText(level)} ${formatNumber(review[level] ?? 0)}` })),
  );
  return [
    labelsRow("person", t("ui.project.labels.person"), review.labeled, { text: t("ui.project.labels.show_labeled"), onClick: () => toData(projectId, "labeled") }),
    ...(review.batch_accepted > 0 ? [el("div", { class: "labels-sub" }, el("dt", { text: t("ui.project.labels.batch") }), el("dd", { class: "num", text: formatNumber(review.batch_accepted) }))] : []),
    labelsRow("suggestion", t("ui.project.labels.suggestions"), review.to_review, { text: t("ui.project.labels.review"), onClick: () => toReview(projectId) }),
    el("div", { class: "labels-sub" }, el("dt", { class: "sr-only", text: t("ui.review.levels") }), el("dd", { class: "labels-levels" }, ...levels)),
    labelsRow("none", t("ui.status.to_label"), review.to_label, { text: t("ui.project.labels.show_to_label"), onClick: () => toData(projectId, "to_label") }),
  ];
}

/**
 * Read how many images have Likely boxes waiting for review, for a type of boxes.
 * @param {Object} project - the project with its `type`.
 * @returns {Promise<number|null>} the images, or null for a type that is not of boxes or when they cannot be read.
 */
export async function readLikelyBoxes(project) {
  if (!BOX_TYPES.has(project.type)) {
    return null;
  }
  try {
    const found = await api(`${typePath(project.id, project.type)}/suggestions/summary`, { quiet: true });
    return found.images?.likely ?? 0;
  } catch {
    return null;
  }
}

/**
 * Build the row of the images with Likely boxes waiting for review, with its link to them in Label.
 * @param {number|null} images - the images (`readLikelyBoxes`); none or null gives no row.
 * @param {string} projectId - the project (for the link).
 * @returns {HTMLElement[]} the row, or nothing.
 */
function likelyBoxesRows(images, projectId) {
  if (!images) {
    return [];
  }
  return [labelsRow("suggestion", t("ui.project.labels.likely_boxes"), images, { text: t("ui.project.labels.review"), onClick: () => toReview(projectId) })];
}

/**
 * Draw the card "Labels": what a person labeled and what the model suggests, never added together, then the flags
 * and checks.
 * @param {HTMLElement} host - the element to fill.
 * @param {Object|null} review - the `suggestions` block of the summary (null for a type of boxes: only the rows of
 *   the flags and checks, and no card without them).
 * @param {string} projectId - the project (for the links).
 * @param {HTMLElement[]} [marks] - the rows of the flags and checks (`markRows`), after the others.
 * @param {number|null} [likelyBoxes] - for a type of boxes, the images with Likely boxes waiting (`readLikelyBoxes`).
 */
export function drawLabels(host, review, projectId, marks = [], likelyBoxes = null) {
  const boxes = likelyBoxesRows(likelyBoxes, projectId);
  host.hidden = !review && boxes.length === 0 && marks.length === 0;
  if (host.hidden) {
    host.replaceChildren();
    return;
  }
  host.replaceChildren(
    el("div", { class: "section-head" }, el("h2", { class: "section-title", text: t("ui.project.labels.title") })),
    el(
      "div",
      { class: "labels-card" },
      el("dl", { class: "labels-list" }, ...(review ? reviewRows(review, projectId) : []), ...boxes, ...marks),
      ...(review?.held_back > 0 ? [el("p", { class: "muted labels-held", text: t("ui.project.labels.held", { count: formatNumber(review.held_back) }) })] : []),
    ),
  );
}
