/**
 * What a delete takes, for the confirmation dialogs of a task, a job and a project: the counts the server gives
 * (`.../impact`: images, labels, reference labels and suggestions) written as a short list.
 * @module components/delete-impact
 */

import { api } from "../shell/api.js";
import { el } from "../shell/dom.js";
import { formatNumber } from "../shell/format.js";
import { t } from "../shell/i18n.js";

const LINES = [
  ["images", "ui.delete.impact.images"],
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
 * Write the counts as a list: the images always, the other lines only when there is something to say.
 * @param {{images: number, labels: number, references: number, suggestions: number}} impact - the counts.
 * @returns {HTMLElement} the `<ul>`.
 */
export function impactList(impact) {
  const items = LINES.filter(([field]) => field === "images" || impact[field] > 0).map(([field, key]) =>
    el("li", { "data-impact": field, text: t(key, { count: impact[field], n: formatNumber(impact[field]) }) }),
  );
  return el("ul", { class: "impact-list" }, ...items);
}
