/**
 * What a delete takes, for the confirmation dialogs of a task, a job and a project: the counts the server gives
 * (`.../impact`: images, labels, reference labels and suggestions; for a project, how many of the images are
 * in its trash) written as a short list.
 * @module components/delete-impact
 */

import { api, reasonText } from "../shell/api.js";
import { el } from "../shell/dom.js";
import { formatNumber } from "../shell/format.js";
import { t } from "../shell/i18n.js";

const LINES = [
  ["images", "ui.delete.impact.images"],
  ["trashed", "ui.delete.impact.trashed"],
  ["labels", "ui.delete.impact.labels"],
  ["references", "ui.delete.impact.references"],
  ["suggestions", "ui.delete.impact.suggestions"],
];

/**
 * Read what a delete would take.
 * @param {string} path - the impact route, for example `/api/projects/p0001/tasks/2/impact`.
 * @returns {Promise<{images: number, labels: number, references: number, suggestions: number}>} the counts.
 */
export function readImpact(path) {
  return api(path, { quiet: true });
}

/**
 * Say in a sentence why a delete cannot go on now, so it is refused before anything is confirmed.
 * @param {{busy: string|null}} impact - the answer of the impact route.
 * @returns {string} for example "It cannot be deleted now: a training is running. Wait for it to finish and try again.", or an empty
 *   text when the project is free.
 */
export function busyText(impact) {
  return impact.busy ? t("ui.delete.busy", { reason: reasonText(impact.busy) }) : "";
}

/**
 * Choose the text of a line: the images whose files other projects keep say that those files stay.
 * @param {string} field - the count of the line.
 * @param {string} key - its usual text.
 * @param {{images: number, kept: (number|undefined)}} impact - the counts.
 * @returns {string} the key of the text.
 */
function imageKey(field, key, impact) {
  if (field !== "images" || !(impact.kept > 0)) {
    return key;
  }
  return impact.kept >= impact.images ? "ui.delete.impact.images_all_kept" : "ui.delete.impact.images_some_kept";
}

/**
 * Write the counts as a list, a line only when there is something to say; with nothing at all the list is hidden.
 * @param {{images: number, labels: number, references: number, suggestions: number, kept: (number|undefined),
 *   trashed: (number|undefined)}} impact - the counts (`kept`: images whose files other projects keep;
 *   `trashed`: images of the project's trash, counted in `images`).
 * @param {boolean} [toTrash=false] - the images go to the trash of the project: their line is a plain count, since
 *   no file, thumbnail or embedding goes yet.
 * @returns {HTMLElement} the `<ul>`.
 */
export function impactList(impact, toTrash = false) {
  const lines = toTrash ? LINES.map(([field, key]) => [field, field === "images" ? "ui.delete.impact.images_to_trash" : key]) : LINES;
  const items = lines.filter(([field]) => impact[field] > 0).map(([field, key]) =>
    el("li", { "data-impact": field, text: t(toTrash ? key : imageKey(field, key, impact), { count: impact[field], n: formatNumber(impact[field]), kept: formatNumber(impact.kept ?? 0) }) }),
  );
  const list = el("ul", { class: "impact-list" }, ...items);
  list.hidden = items.length === 0;
  return list;
}
