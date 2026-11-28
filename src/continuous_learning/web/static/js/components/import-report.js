/**
 * The report card of an import, shown on the Data page after the job ends: how many images were added, how
 * many were duplicates and how many were refused, with every refused file and its reason one click away.
 *
 * Done, cancelled and failed imports have their own title (an icon and a word, never colour alone). Anything
 * the job kept before it stopped is said plainly: cancelling and an interrupted import both keep the images
 * done so far.
 * @module components/import-report
 */

import { codeText } from "../shell/api.js";
import { el } from "../shell/dom.js";
import { formatDate, formatNumber } from "../shell/format.js";
import { hasText, t } from "../shell/i18n.js";
import { icon } from "../shell/icons.js";
import { labelDetails, labelFigures, needsAttention } from "./labeled-report.js";

/**
 * Pick the look of a report: the tone (a CSS class) and the icon.
 * @param {Object} report - the report (see `import-session`).
 * @returns {{tone: string, iconName: string}} "ok" with a check, "warn" with a warning, "danger" with a warning.
 */
function lookOf(report) {
  if (report.state === "failed") {
    return { tone: "danger", iconName: "warning" };
  }
  if (report.state === "cancelled" || report.counts.refused > 0 || needsAttention(report.labels)) {
    return { tone: "warn", iconName: "warning" };
  }
  return { tone: "ok", iconName: "check" };
}

/**
 * Write the title of a report.
 * @param {Object} report - the report.
 * @returns {string} the translated title.
 */
function titleOf(report) {
  if (report.state === "cancelled") {
    return t("ui.data.report.title.cancelled", { count: report.counts.total });
  }
  if (report.state === "failed") {
    return report.errorCode === "interrupted" ? t("ui.data.report.title.interrupted") : t("ui.data.report.title.failed");
  }
  return t("ui.data.report.title.done");
}

/**
 * Say where the images came from and when it ended.
 * @param {Object} report - the report.
 * @returns {string} the line under the title.
 */
function sourceOf(report) {
  const from =
    report.source === "upload"
      ? t("ui.data.report.from_files")
      : t(report.source === "csv" ? "ui.data.report.from_csv" : "ui.data.report.from_folder", { path: report.path ?? "" });
  return report.finished ? `${from} · ${formatDate(report.finished)}` : from;
}

/**
 * Write the sentence that explains how it ended, when the title does not say enough.
 * @param {Object} report - the report.
 * @returns {string} the translated sentence, or an empty text for a clean finish.
 */
function noteOf(report) {
  if (report.state === "cancelled") {
    return t("ui.data.report.note.cancelled");
  }
  if (report.state === "failed") {
    const code = report.errorCode ?? "unknown";
    const reason = hasText(`error.${code}`) || !report.errorText ? codeText(code, report.errorParams) : report.errorText;
    return `${reason} ${t("ui.data.report.note.kept")}`;
  }
  return "";
}

/**
 * Build one number of the report.
 * @param {Object} options - the number.
 * @param {string} options.kind - "ok", "dup", "refused" or "ignored" (a CSS class and the colour).
 * @param {number} options.value - the count.
 * @param {string} options.label - what it counts.
 * @param {string} options.hint - one sentence that explains it.
 * @param {Node} [options.action] - a button that goes where the number leads.
 * @returns {HTMLElement} the list item.
 */
function figure({ kind, value, label, hint, action }) {
  return el(
    "li",
    { class: `figure figure-${kind}` },
    el("strong", { class: "figure-value", text: formatNumber(value) }),
    el("span", { class: "figure-label", text: label }),
    el("span", { class: "muted figure-hint", text: hint }),
    action,
  );
}

/**
 * Build the list of the refused files with the translated reason of each.
 * @param {Object} report - the report.
 * @returns {HTMLElement} the `<details>` element, closed.
 */
function refusedList(report) {
  const items = report.refused.map((item) =>
    el("li", { class: "refused-item" }, el("code", { class: "refused-name", text: item.name }), el("span", { text: codeText(item.code, item.params) })),
  );
  if (report.refusedOmitted > 0) {
    items.push(el("li", { class: "muted", text: t("ui.data.report.refused_more", { count: report.refusedOmitted }) }));
  }
  return el(
    "details",
    { class: "refused-details" },
    el("summary", { class: "btn btn-secondary", text: t("ui.data.report.refused_open", { count: report.counts.refused }) }),
    el("ul", { class: "refused-list" }, ...items),
  );
}

/**
 * Build the report card.
 * @param {Object} report - the report (see `import-session`).
 * @param {Object} options - how the page reacts.
 * @param {number} [options.skipped=0] - files of a dropped folder that were not images and were not sent.
 * @param {Function} options.onShowNew - called when "Show the new images" is pressed.
 * @param {Function} options.onDismiss - called when "Hide report" is pressed.
 * @returns {HTMLElement} the card.
 */
export function createImportReport(report, { skipped = 0, onShowNew, onDismiss }) {
  const { tone, iconName } = lookOf(report);
  const { counts } = report;
  const note = noteOf(report);
  const details = report.known && counts.refused > 0 ? refusedList(report) : null;

  const showNew =
    counts.added > 0
      ? el("button", { type: "button", class: "btn btn-tertiary", onclick: onShowNew, text: t("ui.data.report.show_new") })
      : null;
  const seeRefused = details
    ? el("button", {
        type: "button",
        class: "btn btn-tertiary",
        text: t("ui.data.report.see_refused"),
        onclick: () => {
          details.open = true;
          details.scrollIntoView({ block: "nearest" });
          details.querySelector("summary").focus();
        },
      })
    : null;

  const figures = [
    figure({ kind: "ok", value: counts.added, label: t("ui.data.report.added", { count: counts.added }), hint: t("ui.data.report.added_hint"), action: showNew }),
    figure({ kind: "dup", value: counts.duplicates, label: t("ui.data.report.duplicates", { count: counts.duplicates }), hint: t("ui.data.report.duplicates_hint") }),
    figure({ kind: "refused", value: counts.refused, label: t("ui.data.report.refused", { count: counts.refused }), hint: t("ui.data.report.refused_hint"), action: seeRefused }),
  ];
  if (counts.masks > 0) {
    figures.push(figure({ kind: "ok", value: counts.masks, label: t("ui.data.report.masks", { count: counts.masks }), hint: t("ui.data.report.masks_hint") }));
  }
  if (counts.masks_unsure > 0) {
    figures.push(figure({ kind: "refused", value: counts.masks_unsure, label: t("ui.data.report.masks_unsure", { count: counts.masks_unsure }), hint: t("ui.data.report.masks_unsure_hint") }));
  }
  if (report.known && report.labels) {
    for (const item of labelFigures(report.labels)) {
      figures.push(figure(item));
    }
  }
  if (counts.ignored > 0) {
    figures.push(figure({ kind: "ignored", value: counts.ignored, label: t("ui.data.report.ignored", { count: counts.ignored }), hint: t("ui.data.report.ignored_hint") }));
  }

  const dismiss = el(
    "button",
    { type: "button", class: "btn btn-secondary", onclick: onDismiss },
    icon("close"),
    el("span", { text: t("ui.data.report.dismiss") }),
  );
  return el(
    "section",
    { class: `report report-${tone}`, "aria-labelledby": "report-title", role: "region" },
    el(
      "div",
      { class: "report-head" },
      el("span", { class: "report-icon", "aria-hidden": "true" }, icon(iconName)),
      el("div", { class: "report-text" }, el("h2", { id: "report-title", tabindex: "-1", text: titleOf(report) }), el("p", { class: "muted", text: sourceOf(report) })),
      dismiss,
    ),
    report.known ? el("ul", { class: "figures" }, ...figures) : null,
    ...(report.known && report.labels ? labelDetails(report.labels) : []),
    note ? el("p", { class: "report-note", text: note }) : null,
    skipped > 0 ? el("p", { class: "report-note muted", text: t("ui.data.report.skipped", { count: skipped }) }) : null,
    details,
  );
}
