/**
 * The "Results" dialog of Data > Export: the answers of the model for the chosen images (all of them, a task or the
 * selection of the grid), each with its level in words and its score, written as a CSV and a JSON file; boxes,
 * polygons and masks also get a COCO file with a score. No image is copied. The images kept to measure never give
 * their answer, and the images a person labeled have none. The export runs in the queue: the dialog closes and the
 * export card of the Data page follows it until it says it is done.
 * @module components/results-dialog
 */

import { openDialog } from "../shell/dialog.js";
import { el } from "../shell/dom.js";
import { formatNumber } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { ANOMALY, BOX_TYPES, SHAPE_TYPES } from "../shell/types.js";
import { createFolderField, sendToFolder } from "./training-set-form.js";

const SCOPES = ["all", "selected"];
const SCOPE_TEXT = { all: "ui.export.scope.all", selected: "ui.export.scope.selected" };

/**
 * Give the sentence of what is written for an annotation type.
 * @param {string} type - the annotation type.
 * @returns {string} the key of the sentence.
 */
export function writtenKey(type) {
  if (BOX_TYPES.has(type) || SHAPE_TYPES.has(type)) {
    return "ui.export.results.written_objects";
  }
  return type === ANOMALY ? "ui.export.results.written_anomaly" : "ui.export.results.written";
}

/**
 * Build the body of the request.
 * @param {Object} s - the state of the dialog.
 * @returns {Object} `scope`, `ids` for the selection, `type`, and `task` when the dialog was opened for one.
 */
function resultsBody(s) {
  const body = { scope: s.scope, type: s.project.type };
  if (s.scope === "selected") {
    body.ids = s.selected;
  }
  if (s.task) {
    body.task = s.task.id;
  }
  return body;
}

/**
 * Build the choice of the images: all of them (of the task) or the selection of the grid.
 * @param {Object} s - the state of the dialog (``scope`` changes when the person chooses).
 * @returns {HTMLElement} the block.
 */
function scopeBlock(s) {
  const items = SCOPES.map((value) => {
    const none = value === "selected" && s.selected.length === 0;
    const input = el("input", { type: "radio", name: "results-scope", id: `results-scope-${value}`, value, disabled: none });
    input.checked = value === s.scope;
    input.addEventListener("change", () => (s.scope = value));
    const hint = value !== "selected" ? "" : none ? t("ui.export.selected_none") : t("ui.export.images", { count: s.selected.length, shown: formatNumber(s.selected.length) });
    return el("label", { class: "check", for: input.id }, input, el("span", {}, t(SCOPE_TEXT[value]), hint ? el("span", { class: "muted export-hint", text: hint }) : null));
  });
  return el("fieldset", { class: "labeled-conflicts" }, el("legend", { class: "field-label", text: t("ui.export.scope.title") }), ...items);
}

/**
 * Ask the server to export; the dialog closes once the job is queued.
 * @param {Object} s - the state of the dialog.
 * @returns {Promise<boolean|undefined>} false keeps the dialog open.
 */
async function start(s) {
  const job = await sendToFolder(s.folder, `/api/projects/${s.project.id}/export/results`, resultsBody(s));
  if (job === null) {
    return false;
  }
  window.setTimeout(() => s.onStarted(job), 0);
  return undefined;
}

/**
 * Open the dialog.
 * @param {Object} options - what to show.
 * @param {{id: string, name: string, type: string}} options.project - the project and the annotation type worked on.
 * @param {string[]} [options.selected] - the image ids selected in the grid.
 * @param {Object|null} [options.task] - only the images of this task (as the API gave it).
 * @param {Function} options.onStarted - called with the queued job after the dialog closed.
 * @param {boolean} [options.hasModel] - false when no version of the type is current: the model has no answer
 *   yet, so the dialog says to learn first and offers no folder and no start.
 */
export function openResultsDialog({ project, selected = [], task = null, onStarted, hasModel = true }) {
  const s = { project, selected, task, onStarted, scope: selected.length > 0 ? "selected" : "all" };
  const intro = task ? t("ui.export.results.intro_task", { name: task.name }) : t("ui.export.results.intro", { name: project.name });
  if (!hasModel) {
    openDialog({ title: t("ui.export.results.title"), body: el("div", { class: "form" }, el("p", { text: intro }), el("p", { class: "muted", text: t("ui.review.learn_first") })) });
    return;
  }
  s.folder = createFolderField("results-folder", s.project.id);
  const written = el("details", { class: "export-written" }, el("summary", { text: t("ui.export.written") }), el("p", { class: "muted", text: t(writtenKey(project.type)) }), el("p", { class: "muted", text: t("ui.export.results.kept") }));
  const body = el("div", { class: "form" }, el("p", { text: intro }), scopeBlock(s), s.folder.element, written, s.folder.general);
  openDialog({ title: t("ui.export.results.title"), body, initialFocus: "#results-folder", actions: [{ label: t("ui.export.start"), kind: "primary", onClick: () => start(s) }] });
}
