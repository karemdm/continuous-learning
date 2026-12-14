/**
 * The labelling part of the report of an import with classes: how many images got a class, which ones kept
 * another class (every conflict is listed, with the class it had and the class the file came with), the
 * classes that were created, and the files that were not imported. `import-report.js` draws the figures and
 * puts the details under them. An import with polygons and masks counts objects instead of boxes. An import with boxes,
 * polygons or masks also counts the geometry issues of its labels, with a link to them in Data.
 * @module components/labeled-report
 */

import { el } from "../shell/dom.js";
import { formatNumber } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { withQueryKey } from "../shell/routes.js";
import { ignoredMarks } from "./boxes/boxes-dialog-parts.js";

const BOX_REASON = {
  box_shape: "ui.boximport.report.reason.box_shape",
  box_crowd: "ui.boximport.report.reason.box_crowd",
  box_invalid: "ui.boximport.report.reason.box_invalid",
  box_unreadable: "ui.boximport.report.reason.box_unreadable",
  box_category_unknown: "ui.boximport.report.reason.box_category_unknown",
  box_image_unlisted: "ui.boximport.report.reason.box_image_unlisted",
  box_degenerate: "ui.boximport.report.reason.box_degenerate",
  box_outside: "ui.boximport.report.reason.box_outside",
  shape_kind: "ui.shapeimport.report.reason.shape_kind",
  shape_invalid: "ui.shapeimport.report.reason.shape_invalid",
  shape_crowd: "ui.shapeimport.report.reason.shape_crowd",
  shape_empty: "ui.shapeimport.report.reason.shape_empty",
};
/** The report texts of an import with boxes, by short key. */
const BOX_REPORT = {
  "refused": "ui.boximport.report.refused",
  "refused_hint": "ui.boximport.report.refused_hint",
  "kept": "ui.boximport.report.kept",
  "kept_hint": "ui.boximport.report.kept_hint",
  "replaced": "ui.boximport.report.replaced",
  "replaced_hint": "ui.boximport.report.replaced_hint",
  "in_import": "ui.boximport.report.in_import",
  "in_import_hint": "ui.boximport.report.in_import_hint",
  "merged_open": "ui.boximport.report.merged_open",
  "unlabeled": "ui.boximport.report.unlabeled",
  "unlabeled_hint": "ui.boximport.report.unlabeled_hint",
  "skipped": "ui.boximport.report.skipped",
  "skipped_hint": "ui.boximport.report.skipped_hint",
  "conflicts_open": "ui.boximport.report.conflicts_open",
  "conflict_kept": "ui.boximport.report.conflict_kept",
  "conflict_replaced": "ui.boximport.report.conflict_replaced",
  "refused_open": "ui.boximport.report.refused_open",
};
/** The report texts of an import with polygons and masks: some in its own words, the others shared. */
const SHAPE_REPORT = {
  ...BOX_REPORT,
  "refused": "ui.shapeimport.report.refused",
  "refused_hint": "ui.shapeimport.report.refused_hint",
  "kept": "ui.shapeimport.report.kept",
  "kept_hint": "ui.shapeimport.report.kept_hint",
  "replaced": "ui.shapeimport.report.replaced",
  "replaced_hint": "ui.shapeimport.report.replaced_hint",
  "in_import": "ui.shapeimport.report.in_import",
  "in_import_hint": "ui.shapeimport.report.in_import_hint",
  "unlabeled_hint": "ui.shapeimport.report.unlabeled_hint",
  "skipped": "ui.shapeimport.report.skipped",
  "conflicts_open": "ui.shapeimport.report.conflicts_open",
  "conflict_kept": "ui.shapeimport.report.conflict_kept",
  "conflict_replaced": "ui.shapeimport.report.conflict_replaced",
  "refused_open": "ui.shapeimport.report.refused_open",
};

/**
 * Give the key of a report text of an import with boxes or with polygons and masks.
 * @param {Object} labels - the `labels` of the job result.
 * @param {string} key - the short key, as `refused`.
 * @returns {string} the full key.
 */
function reportKey(labels, key) {
  return (labels.shapes ? SHAPE_REPORT : BOX_REPORT)[key];
}

/**
 * Count the boxes an import with boxes refused.
 * @param {Object} labels - the `labels` of the job result.
 * @returns {number} the total over every reason (0 for an import with classes).
 */
function refusedTotal(labels) {
  return Object.values(labels.refused ?? {}).reduce((sum, count) => sum + count, 0);
}

/**
 * Tell whether a labelling report has something the person should look at.
 * @param {Object|null} labels - the `labels` of the job result, or null.
 * @returns {boolean} true when an image was in two classes, a file was not found or a box was refused (an
 *   image that kept its class or boxes is information, not a problem).
 */
export function needsAttention(labels) {
  return Boolean(labels) && (labels.in_import > 0 || labels.missing_count > 0 || refusedTotal(labels) > 0);
}

/**
 * Describe the geometry issues of the labels of an import (the same checks as the Label strip), with a link to the
 * images in Data (the chip "Geometry issues" pressed).
 * @param {{images: number, issues: number}|undefined} geometry - the `geometry` of the report (none before it was counted).
 * @returns {{kind: string, value: number, label: string, hint: string, action: HTMLElement}} the figure (0 without issues).
 */
export function geometryFigure(geometry) {
  const value = geometry?.issues ?? 0;
  const images = geometry?.images ?? 0;
  const action = el("a", { class: "btn btn-secondary btn-sm", href: withQueryKey(window.location.hash, "issues", "1"), text: t("ui.checks.report_show", { count: images, number: formatNumber(images) }) });
  return { kind: "refused", value, label: t("ui.checks.report", { count: value }), hint: t("ui.checks.report_hint"), action };
}

/**
 * Describe the numbers of the labelling of an import with boxes, or with polygons and masks.
 * @param {Object} labels - the `labels` of the job result (it has `format`; `shapes` with polygons and masks).
 * @returns {Array<{kind: string, value: number, label: string, hint: string}>} the figures to show; the ones that are
 *   zero are left out, except the first.
 */
function boxFigures(labels) {
  const done = labels.set + labels.replaced;
  const refused = refusedTotal(labels);
  const text = (key, params) => t(reportKey(labels, key), params);
  const objects = labels.shapes
    ? [
        { kind: "ok", value: labels.objects, label: t("ui.shapeimport.report.objects", { count: labels.objects }), hint: t("ui.shapeimport.report.objects_hint") },
        { kind: "ok", value: labels.reference, label: t("ui.labeled.report.reference", { count: labels.reference }), hint: t("ui.labeled.report.reference_hint") },
        { kind: "ok", value: labels.reference_objects, label: t("ui.shapeimport.report.reference_objects", { count: labels.reference_objects }), hint: t("ui.boximport.report.reference_boxes_hint") },
      ]
    : [
        { kind: "ok", value: labels.boxes, label: t("ui.boximport.report.boxes", { count: labels.boxes }), hint: t("ui.boximport.report.boxes_hint") },
        { kind: "ok", value: labels.reference, label: t("ui.labeled.report.reference", { count: labels.reference }), hint: t("ui.labeled.report.reference_hint") },
        { kind: "ok", value: labels.reference_boxes, label: t("ui.boximport.report.reference_boxes", { count: labels.reference_boxes }), hint: t("ui.boximport.report.reference_boxes_hint") },
      ];
  const all = [
    { kind: "ok", value: done, label: t("ui.labeled.report.labelled", { count: done }), hint: t("ui.labeled.report.labelled_hint") },
    ...objects,
    { kind: "ok", value: labels.complete, label: t("ui.boximport.report.complete", { count: labels.complete }), hint: t("ui.boximport.report.complete_hint") },
    { kind: "ignored", value: labels.same, label: t("ui.labeled.report.same", { count: labels.same }), hint: t("ui.labeled.report.same_hint") },
    { kind: "refused", value: refused, label: text("refused", { count: refused }), hint: text("refused_hint") },
    { kind: "refused", value: labels.kept, label: text("kept", { count: labels.kept }), hint: text("kept_hint") },
    { kind: "refused", value: labels.replaced, label: text("replaced", { count: labels.replaced }), hint: text("replaced_hint") },
    { kind: "refused", value: labels.in_import, label: text("in_import", { count: labels.in_import }), hint: text("in_import_hint") },
    { kind: "ignored", value: labels.unlabeled, label: text("unlabeled", { count: labels.unlabeled }), hint: text("unlabeled_hint") },
    { kind: "ignored", value: labels.skipped, label: text("skipped", { count: labels.skipped }), hint: text("skipped_hint") },
    { kind: "refused", value: labels.missing_count, label: t("ui.boximport.report.missing", { count: labels.missing_count }), hint: t("ui.boximport.report.missing_hint") },
    geometryFigure(labels.geometry),
  ];
  return all.filter((item, index) => item.value > 0 || index === 0);
}

/**
 * Describe the numbers of the labelling.
 * @param {Object} labels - the `labels` of the job result.
 * @returns {Array<{kind: string, value: number, label: string, hint: string}>} the figures to show; the ones that are
 *   zero are left out.
 */
export function labelFigures(labels) {
  if (labels.format) {
    return boxFigures(labels);
  }
  const done = labels.set + labels.replaced;
  const all = [
    { kind: "ok", value: done, label: t("ui.labeled.report.labelled", { count: done }), hint: t("ui.labeled.report.labelled_hint") },
    { kind: "ok", value: labels.reference ?? 0, label: t("ui.labeled.report.reference", { count: labels.reference ?? 0 }), hint: t("ui.labeled.report.reference_hint") },
    { kind: "ignored", value: labels.same, label: t("ui.labeled.report.same", { count: labels.same }), hint: t("ui.labeled.report.same_hint") },
    { kind: "refused", value: labels.kept, label: t("ui.labeled.report.kept", { count: labels.kept }), hint: t("ui.labeled.report.kept_hint") },
    { kind: "refused", value: labels.replaced, label: t("ui.labeled.report.replaced", { count: labels.replaced }), hint: t("ui.labeled.report.replaced_hint") },
    { kind: "refused", value: labels.in_import, label: t("ui.labeled.report.in_import", { count: labels.in_import }), hint: t("ui.labeled.report.in_import_hint") },
    { kind: "ignored", value: labels.unlabeled, label: t("ui.labeled.report.unlabeled", { count: labels.unlabeled }), hint: t("ui.labeled.report.unlabeled_hint") },
    { kind: "ignored", value: labels.skipped, label: t("ui.labeled.report.skipped", { count: labels.skipped }), hint: t("ui.labeled.report.skipped_hint") },
    { kind: "refused", value: labels.missing_count, label: t("ui.labeled.report.missing", { count: labels.missing_count }), hint: t("ui.labeled.report.missing_hint") },
  ];
  return all.filter((item, index) => item.value > 0 || index === 0);
}

/**
 * Build a closed `<details>` with a list.
 * @param {string} summary - the text of the button that opens it.
 * @param {HTMLElement[]} items - the list items.
 * @returns {HTMLElement} the details element.
 */
function details(summary, items) {
  return el(
    "details",
    { class: "refused-details" },
    el("summary", { class: "btn btn-secondary", text: summary }),
    el("ul", { class: "refused-list" }, ...items),
  );
}


/**
 * Build the notes and lists that go under the figures.
 * @param {Object} labels - the `labels` of the job result.
 * @returns {HTMLElement[]} the created classes, the conflicts and the files not found (each only when there are some).
 */
export function labelDetails(labels) {
  const nodes = [];
  if (labels.classes_created.length > 0) {
    nodes.push(el("p", { class: "report-note", text: t("ui.labeled.report.created", { count: labels.classes_created.length, names: labels.classes_created.join(", ") }) }));
  }
  if (labels.classes_empty?.length > 0) {
    nodes.push(el("p", { class: "report-note", text: t("ui.labeled.report.empty_classes", { count: labels.classes_empty.length, names: labels.classes_empty.join(", ") }) }));
  }
  const boxes = Boolean(labels.format);
  if (ignoredMarks(labels.ignored) !== "") {
    nodes.push(el("p", { class: "report-note", text: t("ui.boximport.report.ignored", { marks: ignoredMarks(labels.ignored) }) }));
  }
  const total = labels.conflicts.length + labels.conflicts_omitted;
  if (total > 0) {
    const kept = boxes ? reportKey(labels, "conflict_kept") : "ui.labeled.report.conflict_kept";
    const replaced = boxes ? reportKey(labels, "conflict_replaced") : "ui.labeled.report.conflict_replaced";
    const items = labels.conflicts.map((item) =>
      el(
        "li",
        { class: "refused-item" },
        el("code", { class: "refused-name", text: item.image }),
        el("span", { text: t(item.kept ? kept : replaced, { from: item.from, to: item.to }) }),
      ),
    );
    if (labels.conflicts_omitted > 0) {
      items.push(el("li", { class: "muted", text: t("ui.labeled.report.conflicts_more", { count: labels.conflicts_omitted }) }));
    }
    nodes.push(details(t(boxes ? reportKey(labels, "conflicts_open") : "ui.labeled.report.conflicts_open", { count: total }), items));
  }
  if (labels.merged?.length > 0) {
    const items = labels.merged.map((item) =>
      el(
        "li",
        { class: "refused-item" },
        el("code", { class: "refused-name", text: item.image }),
        el("span", { text: t("ui.boximport.report.merged_item", { listing: item.listing, boxes: item.boxes, added: item.added }) }),
      ),
    );
    nodes.push(details(t(reportKey(labels, "merged_open"), { count: labels.merged.length }), items));
  }
  const refused = refusedTotal(labels);
  if (refused > 0) {
    const items = labels.refused_items.map((item) =>
      el("li", { class: "refused-item" }, el("code", { class: "refused-name", text: item.image || "—" }), el("span", { text: t(BOX_REASON[item.reason] ?? BOX_REASON.box_invalid) })),
    );
    if (labels.refused_omitted > 0) {
      items.push(el("li", { class: "muted", text: t("ui.boximport.report.refused_more", { count: labels.refused_omitted }) }));
    }
    nodes.push(details(t(reportKey(labels, "refused_open"), { count: refused }), items));
  }
  if (labels.missing_count > 0) {
    const items = labels.missing.map((name) => el("li", { class: "refused-item" }, el("code", { class: "refused-name", text: name || "?" })));
    if (labels.missing_omitted > 0) {
      items.push(el("li", { class: "muted", text: t("ui.labeled.missing_more", { count: labels.missing_omitted }) }));
    }
    nodes.push(details(t(boxes ? "ui.boximport.missing" : "ui.labeled.missing", { count: labels.missing_count }), items));
  }
  return nodes;
}
