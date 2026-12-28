/**
 * Label the images selected in the Data grid with one class, using the same class picker (search included) as
 * the Label screen. The class is asked in a dialog; the images are sent to `POST /labels/bulk` in chunks; the
 * grid shows the new class chips at once and clears the selection (so the next batch holds only what the person
 * selects next); and any image that could not be written is listed with its reason, so nothing fails silently.
 * @module components/batch-label
 */

import { ApiError, api, codeText } from "../shell/api.js";
import { openDialog } from "../shell/dialog.js";
import { el } from "../shell/dom.js";
import { t } from "../shell/i18n.js";
import { pushRecent } from "../shell/recent-classes.js";
import { showToast } from "../shell/toast.js";
import { typePath } from "../shell/types.js";
import { openClassDialog } from "./class-dialog.js";
import { idPieces, readSelectedImages } from "./selected-images.js";

/**
 * Show the images a batch could not label, each with its reason.
 * @param {Array<{image_id: string, code: string, params: Object}>} failed - the failures of the API.
 * @param {Map<string, string>} names - image names by id.
 */
function showFailures(failed, names) {
  const items = failed.map((failure) =>
    el("li", { class: "refused-item" }, el("span", { class: "refused-name", text: names.get(failure.image_id) ?? failure.image_id }), el("span", { text: codeText(failure.code, failure.params) })),
  );
  openDialog({
    title: t("ui.batch.failed_title", { count: failed.length }),
    body: el("div", { class: "form" }, el("p", { text: t("ui.batch.failed_body") }), el("ul", { class: "refused-list" }, ...items)),
  });
}

/**
 * Send the images and report what happened.
 * @param {Object} s - what is labelled: `project`, `ids`, `names`, `grid` and `onLabeled`.
 * @param {{id: string, name: string}} item - the class chosen.
 * @returns {Promise<void>} resolves when the images are sent and the result is shown.
 */
async function labelImages(s, item) {
  const { project, ids, grid } = s;
  pushRecent(project.id, item.id);
  const updated = [];
  const failed = [];
  try {
    for (const piece of idPieces(ids)) {
      const answer = await api(`${typePath(project.id, project.type)}/labels/bulk`, { method: "POST", body: { image_ids: piece, class_id: item.id } });
      updated.push(...answer.updated);
      failed.push(...answer.failed);
    }
  } catch (error) {
    if (!(error instanceof ApiError)) {
      throw error;
    }
  }
  if (updated.length > 0) {
    grid.setLabels(updated, { class_id: item.id, source: "human", rev: 0 });
    grid.clearSelection();  // kept, it would ride along unseen into the next batch and replace those classes too
    showToast(t("ui.batch.done", { count: updated.length, name: item.name }), { kind: "ok" });
    s.onLabeled(updated, item.id);
  }
  if (failed.length > 0) {
    showFailures(failed, s.names);
  }
}

/**
 * Ask for a class and label the selected images with it.
 * @param {Object} options - what to label.
 * @param {{id: string, name: string, type: string}} options.project - the project and the annotation type worked on.
 * @param {Array<{id: string, name: string, color: string}>} options.classes - its classes in order.
 * @param {Object} options.grid - the image grid (its selection is labelled and its chips redrawn).
 * @param {Function} options.onLabeled - called with `(ids, classId)` after some images were labelled.
 * @returns {Promise<void>} resolves when the dialog is open.
 */
export async function startBatchLabel({ project, classes, grid, onLabeled }) {
  const chosen = await readSelectedImages(grid);  // every selected image, also the pages not read yet
  if (!chosen || chosen.length === 0) {
    return;
  }
  const ids = chosen.map((image) => image.id);
  const names = new Map(chosen.map((image) => [image.id, image.name]));
  const replaced = chosen.filter((image) => image.label).length;
  let counts = {};
  try {
    ({ per_class: counts } = await api(`${typePath(project.id, project.type)}/labels/summary`, { quiet: true }));
  } catch (error) {
    /* the classes show without counts */
  }
  const notes = [t("ui.batch.note")];
  if (replaced > 0) {
    notes.push(t("ui.batch.replace", { count: replaced }));
  }

  openClassDialog({
    projectId: project.id,
    title: t("ui.batch.title", { count: ids.length }),
    notes,
    classes,
    counts,
    describe: (item) => t("ui.batch.label_as", { name: item.name }),
    onPick: (item) => labelImages({ project, ids, names, grid, onLabeled }, item),
  });
}
