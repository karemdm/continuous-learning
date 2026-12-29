/**
 * The counts of flags and checks outside Data and Label: the links of Overview that open the grid of Data filtered
 * by them or start "Check labels" on the Label screen, and the line of Evaluate that says how many images kept to measure are flagged. A flag or a check never changes what a model learns or how it is measured.
 * @module components/mark-links
 */

import { api } from "../shell/api.js";
import { sectionHref } from "../shell/current-project.js";
import { el } from "../shell/dom.js";
import { formatNumber } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { icon } from "../shell/icons.js";
import { requestFilter, requestReview } from "../shell/image-filter.js";

/**
 * Open the grid of Data filtered by a flag or a check.
 * @param {string} projectId - the project.
 * @param {"all"|"labeled"} kind - the images of the list.
 * @param {{flagged?: boolean, checked?: boolean|null}} marks - the chips to press.
 */
function openMarkedData(projectId, kind, marks) {
  requestFilter(projectId, { kind, classIds: [], marks });
  window.location.hash = sectionHref("data");
}

/**
 * Open the Label screen in "Check labels" on every labeled image not checked yet.
 * @param {string} projectId - the project.
 */
function openCheck(projectId) {
  requestReview(projectId, { segment: null, level: null, includeReference: false, check: "all" });
  window.location.hash = sectionHref("label");
}

/**
 * Give the rows of the card "Labels" of Overview for the flags and checks: "Not checked yet", "Flagged" and "Open notes", each
 * with its count and the link to the grid of Data filtered by it ("Not checked yet" also starts "Check labels" in
 * Label); nothing while no label waits and nothing is flagged.
 * @param {{flagged: number, not_checked: number, open_notes?: number}|null} marks - the counts (`GET .../marks`), null when not read.
 * @param {{id: string, type: string}} project - the project and the type on screen.
 * @param {Function} row - draws one row (`labelsRow(kind, name, count, link)` of Overview).
 * @returns {HTMLElement[]} the rows.
 */
export function markRows(marks, project, row) {
  if (!marks) {
    return [];
  }
  const rows = [];
  if (marks.not_checked > 0) {
    rows.push(row("none", t("ui.project.labels.not_checked"), marks.not_checked, [
      { text: t("ui.project.labels.show_not_checked"), onClick: () => openMarkedData(project.id, "labeled", { checked: false }) },
      { text: t("ui.check.open"), title: t("ui.check.open_help"), onClick: () => openCheck(project.id) },
    ], t("ui.project.labels.not_checked_help")));
  }
  if (marks.flagged > 0) {
    rows.push(row("none", t("ui.project.labels.flagged"), marks.flagged, { text: t("ui.project.labels.show_flagged"), onClick: () => openMarkedData(project.id, "all", { flagged: true }) }, t("ui.project.labels.flagged_help")));
  }
  if (marks.open_notes > 0) {
    rows.push(row("none", t("ui.project.labels.notes"), marks.open_notes, { text: t("ui.project.labels.show_notes"), onClick: () => openMarkedData(project.id, "all", { notes: true }) }, t("ui.project.labels.notes_help")));
  }
  return rows;
}

/**
 * Count the images kept to measure that are flagged.
 * @param {{id: string, type: string}} project - the project and the type on screen.
 * @returns {Promise<number>} the count (0 when it could not be read).
 */
async function countFlaggedReference(project) {
  try {
    const data = await api(`/api/projects/${project.id}/images?role=measure&flagged=true&limit=1&type=${encodeURIComponent(project.type)}`, { quiet: true });
    return data.total ?? 0;
  } catch (error) {
    return 0;
  }
}

/**
 * Draw the line of Evaluate under the reference set when images kept to measure are flagged, with the link to the
 * flagged images of Data; nothing while none is.
 * @param {HTMLElement} host - the element to fill (hidden while there is nothing to say).
 * @param {{id: string, type: string}} project - the project and the type on screen.
 * @returns {Promise<void>} resolves when the line is drawn.
 */
export async function drawFlaggedReference(host, project) {
  const count = await countFlaggedReference(project);
  host.hidden = count === 0;
  if (count === 0) {
    host.replaceChildren();
    return;
  }
  host.replaceChildren(
    el("span", { class: "mark-line-icon", "aria-hidden": "true" }, icon("flag")),
    el("span", { text: t("ui.evaluate.flagged", { count, number: formatNumber(count) }) }),
    el("button", { type: "button", class: "btn btn-link btn-sm", text: t("ui.evaluate.flagged_show"), onclick: () => openMarkedData(project.id, "all", { flagged: true }) }),
  );
}
