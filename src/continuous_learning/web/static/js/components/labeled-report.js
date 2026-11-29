/**
 * The labelling part of the report of an import with classes: how many images got a class, which ones kept
 * another class (every conflict is listed, with the class it had and the class the file came with), the
 * classes that were created, and the files that were not imported. `import-report.js` draws the figures and
 * puts the details under them.
 * @module components/labeled-report
 */

import { el } from "../shell/dom.js";
import { t } from "../shell/i18n.js";

/**
 * Tell whether a labelling report has something the person should look at.
 * @param {Object|null} labels - the `labels` of the job result, or null.
 * @returns {boolean} true when an image kept another class, was in two classes, or a file was not found.
 */
export function needsAttention(labels) {
  return Boolean(labels) && (labels.kept > 0 || labels.in_import > 0 || labels.missing_count > 0);
}

/**
 * Describe the numbers of the labelling.
 * @param {Object} labels - the `labels` of the job result.
 * @returns {Array<{kind: string, value: number, label: string, hint: string}>} the figures to show; the ones that are
 *   zero are left out.
 */
export function labelFigures(labels) {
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
  const total = labels.conflicts.length + labels.conflicts_omitted;
  if (total > 0) {
    const items = labels.conflicts.map((item) =>
      el(
        "li",
        { class: "refused-item" },
        el("code", { class: "refused-name", text: item.image }),
        el("span", { text: t(item.kept ? "ui.labeled.report.conflict_kept" : "ui.labeled.report.conflict_replaced", { from: item.from, to: item.to }) }),
      ),
    );
    if (labels.conflicts_omitted > 0) {
      items.push(el("li", { class: "muted", text: t("ui.labeled.report.conflicts_more", { count: labels.conflicts_omitted }) }));
    }
    nodes.push(details(t("ui.labeled.report.conflicts_open", { count: total }), items));
  }
  if (labels.missing_count > 0) {
    const items = labels.missing.map((name) => el("li", { class: "refused-item" }, el("code", { class: "refused-name", text: name })));
    if (labels.missing_omitted > 0) {
      items.push(el("li", { class: "muted", text: t("ui.labeled.missing_more", { count: labels.missing_omitted }) }));
    }
    nodes.push(details(t("ui.labeled.missing", { count: labels.missing_count }), items));
  }
  return nodes;
}
