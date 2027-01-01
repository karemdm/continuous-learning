/**
 * The report of an import, shown on the Data page after the job ends. It is a strip of one line: what happened
 * with the counts inline (added, duplicates, refused, boxes or classes kept). The figures, where the images came
 * from, the refused files with their reasons and the other details open with one button. Colour carries meaning:
 * green for a clean finish, blue for information (duplicates, boxes kept), amber when a file was refused or a
 * name was not found, red for a failed import. Only a failed import starts open. A clean report (green or blue)
 * stays in its place while that place is on screen; once the page is scrolled past it, it follows as a toast at the
 * bottom corner, goes back into its place when that place comes back, and its Details bring it back too.
 *
 * Done, cancelled and failed imports have their own icon and words (never colour alone). Anything the job kept
 * before it stopped is said plainly: cancelling and an interrupted import both keep the images done so far.
 * @module components/import-report
 */

import { codeText } from "../shell/api.js";
import { el } from "../shell/dom.js";
import { folderName, formatDate, formatList, formatNumber, sourceFormatName } from "../shell/format.js";
import { hasText, t } from "../shell/i18n.js";
import { icon } from "../shell/icons.js";
import { labelsOnKnownImages } from "../shell/job-names.js";
import { labelDetails, labelFigures, needsAttention } from "./labeled-report.js";
import { pathLine } from "./path-line.js";

/** Time a clean report stays in the page before it becomes a toast (ms). */
const DOCK_AFTER_MS = 10000;

/** Time that toast stays before it goes away, as any other toast does (ms). */
const TOAST_STAY_MS = 8000;

/** How long the pointer must rest before the report leaves the page: the tabs under it move up (ms). */
const POINTER_REST_MS = 2000;

let lastPointerMove = 0;
let watching = false;

/** Note when the pointer moves (started with the first report, never when the module loads). */
function watchPointer() {
  if (!watching) {
    watching = true;
    document.addEventListener("pointermove", () => {
      lastPointerMove = Date.now();
    }, { passive: true });
  }
}

/** The width from which the docked report is drawn as a toast (the same as the stylesheet). */
const TOAST_WIDTH = "(min-width: 768px)";

/**
 * Say whether the place of the report is on screen: its holder keeps the height of the report while it is a toast.
 * @param {HTMLElement} section - the report.
 * @returns {boolean} true while some of that place is inside the window.
 */
function placeInView(section) {
  const { top, bottom } = (section.parentElement ?? section).getBoundingClientRect();
  return bottom > 0 && top < window.innerHeight;
}

/**
 * Take the report out of the page into the toast, keeping its place so the page under it does not move.
 * @param {HTMLElement} section - the report.
 */
function dock(section) {
  section.parentElement?.style.setProperty("min-block-size", `${section.offsetHeight}px`);
  section.classList.add("report-docked");
}

/**
 * Put the toast back into its place in the page.
 * @param {HTMLElement} section - the report.
 */
function undock(section) {
  section.classList.remove("report-docked");
  section.parentElement?.style.removeProperty("min-block-size");
}

/**
 * Hide the report, giving its place back to the page first.
 * @param {HTMLElement} section - the report.
 * @param {Function} [onDismiss] - hides the report.
 */
function leave(section, onDismiss) {
  undock(section);
  onDismiss?.();
}

/**
 * Close the report that became a toast, once nobody is using it: the numbers are already on the page, so it does
 * not stay in the corner for good. While the pointer or the focus is on it, it waits; when its place in the page is
 * back on screen, it goes back there and waits to be scrolled past again; opening its Details takes it back into the
 * page and it stays there.
 * @param {HTMLElement} section - the report.
 * @param {HTMLElement} more - its details.
 * @param {Function} [onDismiss] - hides the report.
 */
function closeWhenIdle(section, more, onDismiss) {
  if (!section.isConnected || !section.classList.contains("report-docked")) {
    return;
  }
  if (placeInView(section)) {
    undock(section);
    setTimeout(() => dockWhenIdle(section, more, onDismiss), POINTER_REST_MS);
    return;
  }
  if (section.matches(":hover, :focus-within")) {
    setTimeout(() => closeWhenIdle(section, more, onDismiss), TOAST_STAY_MS);
    return;
  }
  leave(section, onDismiss);
}

/**
 * Move a clean report out of the page into a toast once its place is scrolled out of sight and nobody is using it:
 * while its place is on screen, the pointer or the focus is on it, its details are open, or the pointer moved a
 * moment ago, it waits another while. A report taken off the page stops waiting. Where the report is a toast (not
 * on a phone) it then goes away after a while.
 * @param {HTMLElement} section - the report.
 * @param {HTMLElement} more - its details.
 * @param {Function} [onDismiss] - hides the report.
 */
function dockWhenIdle(section, more, onDismiss) {
  if (!section.isConnected) {
    return;
  }
  if (!more.hidden || section.matches(":hover, :focus-within")) {
    setTimeout(() => dockWhenIdle(section, more, onDismiss), DOCK_AFTER_MS);
    return;
  }
  if (Date.now() - lastPointerMove < POINTER_REST_MS) {
    setTimeout(() => dockWhenIdle(section, more, onDismiss), POINTER_REST_MS);  // the page moves under a pointer in use
    return;
  }
  if (placeInView(section)) {
    setTimeout(() => dockWhenIdle(section, more, onDismiss), POINTER_REST_MS);  // in sight it stays in its place
    return;
  }
  dock(section);
  if (window.matchMedia(TOAST_WIDTH).matches) {
    setTimeout(() => closeWhenIdle(section, more, onDismiss), TOAST_STAY_MS);
  }
}

/**
 * Pick the look of a report: the tone (a CSS class) and the icon.
 * @param {Object} report - the report (see `import-session`).
 * @returns {{tone: string, iconName: string}} "ok" with a check (images were added and nothing needs attention:
 *   duplicates and kept labels are counted in the line, they do not change the tone), "info" (nothing new) with a
 *   check, "warn" with a warning (something refused, not found or cancelled), "danger" with a warning (failed).
 */
function lookOf(report) {
  if (report.state === "failed") {
    return { tone: "danger", iconName: "warning" };
  }
  if (report.state === "cancelled" || report.counts.refused > 0 || needsAttention(report.labels)) {
    return { tone: "warn", iconName: "warning" };
  }
  if (report.counts.added === 0 && !(report.counts.restored > 0)) {
    return { tone: "info", iconName: "check" };  // nothing new: a note, not a success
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
 * Say where the images came from and when it ended. A CSV or a source of boxes or shapes is named by its last part; a
 * plain folder is not, since the Source line below it gives the whole path.
 * @param {Object} report - the report.
 * @returns {string} for example "Nov 29, 2026, 3:02 PM", or "From the CSV list.csv · Nov 29, 2026, 3:02 PM".
 */
function sourceOf(report) {
  const folder = !["upload", "masks", "boxes", "shapes", "csv"].includes(report.source);
  const from =
    folder && report.path
      ? ""
      : report.source === "upload"
      ? t("ui.data.report.from_files")
      : report.source === "masks"
        ? t("ui.data.report.from_masks")
        : report.source === "boxes" || report.source === "shapes"
        ? t("ui.data.report.from_boxes", { format: sourceFormatName(report.format), path: folderName(report.path) })
        : t(report.source === "csv" ? "ui.data.report.from_csv" : "ui.data.report.from_folder", { path: folderName(report.path) });
  return [from, report.finished ? formatDate(report.finished) : ""].filter(Boolean).join(" · ");
}

/**
 * Write the sentence of the one-line report: the counts inline, the ones that matter only when they are not zero
 * (the number added is always there). A cancelled or failed import says so instead.
 * @param {Object} report - the report.
 * @returns {string} for example "Import finished: 0 added, 10 duplicates, 5 kept their boxes.".
 */
function lineOf(report) {
  if (report.state !== "done") {
    return titleOf(report);
  }
  const { counts, labels } = report;
  const onKnown = report.known && labelsOnKnownImages(counts, labels);
  const parts = onKnown
    ? [t("ui.activity.result.labels_on_known", { count: labels.set })]  // not "0 added, 40 duplicates"
    : [t("ui.data.report.sum.added", { count: counts.added })];
  if (counts.duplicates > 0 && !onKnown) {
    parts.push(t("ui.data.report.sum.duplicates", { count: counts.duplicates }));
  }
  if (counts.restored > 0) {
    parts.push(t("ui.data.report.sum.restored", { count: counts.restored }));
  }
  if (counts.similar > 0) {
    parts.push(t("ui.data.report.sum.similar", { count: counts.similar }));
  }
  if (counts.refused > 0) {
    parts.push(t("ui.data.report.sum.refused", { count: counts.refused }));
  }
  if (counts.ignored > 0) {
    parts.push(t("ui.data.report.sum.ignored", { count: counts.ignored }));  // a folder with no image says why nothing came
  }
  if (counts.unreadable > 0) {
    parts.push(t("ui.data.report.sum.unreadable", { count: counts.unreadable }));
  }
  if (report.dataFolders?.length > 0) {  // the copies and thumbnails of the app are never offered as images
    parts.push(t("ui.data.report.sum.data_folders", { count: report.dataFolders.length }));
  }
  if (report.known && labels?.kept > 0) {
    parts.push(t(labels.format ? "ui.data.report.sum.kept_boxes" : "ui.data.report.sum.kept_classes", { count: labels.kept }));
  }
  return t(onKnown ? "ui.data.report.sum.done_labels" : "ui.data.report.sum.done", { parts: formatList(parts) });
}

/**
 * Tell whether the details start open: only when the import failed (the reason is in them).
 * @param {Object} report - the report.
 * @returns {boolean} true for a failed import.
 */
function needsLook(report) {
  return lookOf(report).tone === "danger";
}

/**
 * Write the sentence that explains how it ended, when the title does not say enough.
 * @param {Object} report - the report.
 * @returns {string} the translated sentence, or an empty text for a clean finish.
 */
function noteOf(report) {
  if (report.state === "cancelled") {
    const pending = report.labels?.pending ?? 0;
    if (pending > 0) {
      const done = report.labels.to_label - pending;
      return t("ui.data.report.note.cancelled_labels", { done, total: report.labels.to_label, pending });
    }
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
 * @param {string} options.hint - one sentence that explains it (the tooltip of the tile).
 * @returns {HTMLElement} the list item (a tile of a 12 px label and a 20 px number).
 */
function figure({ kind, value, label, hint }) {
  return el(
    "li",
    { class: `figure figure-${kind}`, title: hint },
    el("strong", { class: "figure-value", text: formatNumber(value) }),
    el("span", { class: "figure-label", text: label }),
  );
}

/**
 * Build a closed `<details>` with a list of files, each with the reason it is there (or under a heading that
 * says it for several).
 * @param {Object} options - the list.
 * @param {{name?: string, reason?: string, heading?: string}[]} options.rows - the files, and the headings.
 * @param {number} options.omitted - how many more files are counted but not listed.
 * @param {string} options.summary - the text of the button that opens the list.
 * @param {string} options.kind - "refused", "dup" or "ignored" (a CSS class).
 * @returns {HTMLElement} the `<details>` element, closed.
 */
function fileList({ rows, omitted, summary, kind }) {
  const items = rows.map((row) =>
    row.heading
      ? el("li", { class: "refused-heading", text: row.heading })
      : el("li", { class: "refused-item" }, el("code", { class: "refused-name", text: row.name }), row.reason ? el("span", { text: row.reason }) : null),
  );
  if (omitted > 0) {
    items.push(el("li", { class: "muted", text: t("ui.report.more_not_listed", { count: omitted }) }));
  }
  return el(
    "details",
    { class: `refused-details refused-details-${kind}` },
    el("summary", { class: "btn btn-secondary", text: summary }),
    el("ul", { class: "refused-list" }, ...items),
  );
}

/**
 * Give the rows of the duplicates: each reason said once, as a heading over the files it applies to, each file by
 * its path inside the import (two files of one name in different folders differ).
 * @param {Object[]} duplicates - the duplicates of the report (`name`, `path`, `alias`).
 * @returns {Object[]} the rows: `{heading}` for a reason, `{name}` for a file.
 */
function duplicateGroups(duplicates) {
  const rows = [];
  for (const alias of [false, true]) {
    const files = duplicates.filter((item) => Boolean(item.alias) === alias);
    if (files.length > 0) {
      rows.push({ heading: t(alias ? "ui.data.report.duplicate_alias" : "ui.data.report.duplicate_reason") });
      rows.push(...files.map((item) => ({ name: item.path ?? item.name })));
    }
  }
  return rows;
}

/**
 * Build the lists of a report: the files refused (with the reason), duplicates and ignored, and the folders
 * that could not be read.
 * @param {Object} report - the report.
 * @returns {{refused: ?HTMLElement, duplicates: ?HTMLElement, ignored: ?HTMLElement, unreadable: ?HTMLElement}}
 *   each list, or null when the report has no such files or does not know its counts.
 */
function fileLists(report) {
  const { counts } = report;
  const none = { refused: null, duplicates: null, ignored: null, unreadable: null };
  if (!report.known) {
    return none;
  }
  const refusedRows = report.refused.map((item) => ({ name: item.name, reason: codeText(item.code, item.params) }));
  const duplicateRows = duplicateGroups(report.duplicates);
  const ignoredRows = report.ignored.map((name) => ({ name, reason: t("ui.data.report.ignored_reason") }));
  const unreadableRows = (report.unreadable ?? []).map((name) => ({ name, reason: t("ui.data.report.unreadable_reason") }));
  return {
    refused: counts.refused > 0 ? fileList({ rows: refusedRows, omitted: report.refusedOmitted, kind: "refused", summary: t("ui.data.report.refused_open", { count: counts.refused }) }) : null,
    duplicates: counts.duplicates > 0 ? fileList({ rows: duplicateRows, omitted: report.duplicatesOmitted, kind: "dup", summary: t("ui.data.report.duplicates_open", { count: counts.duplicates }) }) : null,
    ignored: counts.ignored > 0 ? fileList({ rows: ignoredRows, omitted: report.ignoredOmitted, kind: "ignored", summary: t("ui.data.report.ignored_open", { count: counts.ignored }) }) : null,
    unreadable: counts.unreadable > 0 ? fileList({ rows: unreadableRows, omitted: report.unreadableOmitted ?? 0, kind: "refused", summary: t("ui.data.report.unreadable_open", { count: counts.unreadable }) }) : null,
  };
}

/**
 * Build the report.
 * @param {Object} report - the report (see `import-session`).
 * @param {Object} options - how the page reacts.
 * @param {number} [options.skipped=0] - files of a dropped folder that were not images and were not sent.
 * @param {Function} options.onShowNew - called when "Show the new images" is pressed.
 * @param {Function} options.onDismiss - called when "Hide report" is pressed.
 * @param {boolean} [options.collapsed=false] - keep the details closed even for a failed import (an older result
 *   while a newer one is on screen).
 * @returns {HTMLElement} the card: the line, and under it the details (hidden until asked for, unless the import
 *   needs a look).
 */
export function createImportReport(report, { skipped = 0, onShowNew, onDismiss, collapsed = false }) {
  const { tone, iconName } = lookOf(report);
  const { counts } = report;
  const note = noteOf(report);
  const lists = fileLists(report);
  const expanded = needsLook(report) && !collapsed;

  const showNew =
    counts.added > 0
      ? el("button", { type: "button", class: "btn btn-secondary btn-sm", onclick: onShowNew, text: t("ui.data.report.show_new") })
      : null;
  const figures = [figure({ kind: "ok", value: counts.added, label: t("ui.data.report.added", { count: counts.added }), hint: t("ui.data.report.added_hint") })];
  if (counts.duplicates > 0) {  // a zero is left out unless it is the reason for the state ("0 added")
    figures.push(figure({ kind: "dup", value: counts.duplicates, label: t("ui.data.report.duplicates", { count: counts.duplicates }), hint: t("ui.data.report.duplicates_hint") }));
  }
  if (counts.similar > 0) {
    figures.push(figure({ kind: "dup", value: counts.similar, label: t("ui.data.report.similar", { count: counts.similar }), hint: t("ui.data.report.similar_hint") }));
  }
  if (counts.restored > 0) {
    figures.push(figure({ kind: "ok", value: counts.restored, label: t("ui.data.report.restored", { count: counts.restored }), hint: t("ui.data.report.restored_hint") }));
  }
  if (counts.refused > 0) {
    figures.push(figure({ kind: "refused", value: counts.refused, label: t("ui.data.report.refused", { count: counts.refused }), hint: t("ui.data.report.refused_hint") }));
  }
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
  if (counts.unreadable > 0) {
    figures.push(figure({ kind: "refused", value: counts.unreadable, label: t("ui.data.report.unreadable", { count: counts.unreadable }), hint: t("ui.data.report.unreadable_hint") }));
  }

  const origin = [sourceOf(report), report.state === "done" && report.task ? report.task.name : ""].filter(Boolean).join(" · ");
  const more = el(
    "div",
    { class: "report-more", id: "report-more", hidden: !expanded },
    origin ? el("p", { class: "report-note muted", text: origin }) : null,
    report.path && report.source !== "upload" ? pathLine(report.path, t("ui.data.report.source_path")) : null,
    report.known ? el("ul", { class: "figures" }, ...figures) : null,
    ...(report.known && report.labels ? labelDetails(report.labels) : []),
    note ? el("p", { class: "report-note", text: note }) : null,
    report.dataFolders?.length > 0 ? el("p", { class: "report-note muted", text: t("ui.data.report.data_folders_note", { path: report.dataFolders.join(", ") }) }) : null,
    skipped > 0 ? el("p", { class: "report-note muted", text: t("ui.data.report.skipped", { count: skipped }) }) : null,
    lists.refused,
    lists.duplicates,
    lists.ignored,
    lists.unreadable,
  );
  const toggle = el("button", { type: "button", class: "btn btn-secondary btn-sm", "aria-expanded": String(expanded), "aria-controls": "report-more" }, el("span", { text: t("ui.data.report.details") }));
  toggle.addEventListener("click", () => {
    const card = toggle.closest(".report");
    if (card?.classList.contains("report-docked")) {
      undock(card);  // a toast goes back into the page to open
    }
    more.hidden = !more.hidden;
    toggle.setAttribute("aria-expanded", String(!more.hidden));
  });
  const dismiss = el(
    "button",
    { type: "button", class: "btn btn-secondary btn-sm", "aria-label": t("ui.data.report.dismiss"), title: t("ui.data.report.dismiss"), onclick: () => leave(section, onDismiss) },
    icon("close"),
    el("span", { class: "report-dismiss-text", text: t("ui.data.report.dismiss") }),
  );
  const section = el(
    "section",
    { class: `report report-compact report-${tone}`, "aria-labelledby": "report-title", role: "region" },
    el(
      "div",
      { class: "report-head" },
      el("span", { class: "report-icon", "aria-hidden": "true" }, icon(iconName)),
      el(
        "div",
        { class: "report-text" },
        el("h2", { id: "report-title", tabindex: "-1", text: lineOf(report) }),
      ),
      el("div", { class: "report-actions" }, showNew, toggle, dismiss),
    ),
    more,
  );
  if (tone === "ok" || tone === "info") {
    watchPointer();
    setTimeout(() => dockWhenIdle(section, more, onDismiss), DOCK_AFTER_MS);
  }
  return section;
}
