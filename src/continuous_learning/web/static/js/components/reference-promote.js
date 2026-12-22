/**
 * "Use as examples": turn the reference labels of the images selected in the Data grid into the person's own
 * labels. It is an explicit action with a confirmation that says what changes: the images start to teach and
 * leave the evaluation, so the measure no longer uses them. For boxes it is the reference boxes (and the
 * "all drawn" mark) that become the person's boxes. Images that have no reference, or that the person
 * already labelled, are not changed and are counted in the answer.
 * @module components/reference-promote
 */

import { ApiError, api, errorText } from "../shell/api.js";
import { openDialog } from "../shell/dialog.js";
import { el } from "../shell/dom.js";
import { formatNumber } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { showToast } from "../shell/toast.js";
import { BOX_TYPES, typePath } from "../shell/types.js";
import { sendInPieces } from "./selected-images.js";

/** The texts of the dialog and of the toast for the class of the image. */
const LABEL_TEXTS = {
  title: "ui.reference.promote.title",
  body: "ui.reference.promote.body",
  effect: "ui.reference.promote.effect",
  done: "ui.reference.promote.done",
};

/** The same for the boxes of the image. */
const BOX_TEXTS = {
  title: "ui.reference.promote.title_boxes",
  body: "ui.reference.promote.body_boxes",
  effect: "ui.reference.promote.effect_boxes",
  done: "ui.reference.promote.done_boxes",
};

/**
 * Tell whether an image of the grid has a reference label that is still part of the evaluation.
 * @param {{label: Object|null, boxes: number, reference: {seen: boolean}|null}} image - the image as the API gave it.
 * @returns {boolean} true when it can be promoted.
 */
export function canPromote(image) {
  return Boolean(image.reference) && !image.reference.seen && !image.label && !image.boxes;
}

/**
 * Send the images.
 * @param {Object} state - what to send and where to show the answer.
 * @param {{id: string, type: string}} state.project - the project and the annotation type worked on.
 * @param {string[]} state.ids - the images to promote.
 * @param {Object} state.texts - the text keys of the dialog and of the toast.
 * @param {HTMLElement} state.failure - the line that shows the refusal.
 * @param {Function} state.onDone - called with the ids that were promoted.
 * @returns {Promise<boolean|undefined>} false (keeps the dialog open) when the API refused.
 */
async function promote({ project, ids, texts, failure, onDone }) {
  failure.textContent = "";
  try {
    let boxes = 0;
    const updated = await sendInPieces(ids, async (piece) => {
      const answer = await api(`${typePath(project.id, project.type)}/labels/promote`, { method: "POST", body: { image_ids: piece }, quiet: true });
      boxes += answer.boxes ?? 0;
      return answer.updated;
    });
    showToast(t(texts.done, { count: updated.length, images: formatNumber(updated.length), boxes: formatNumber(boxes) }), { kind: "ok" });
    onDone(updated);
    return undefined;
  } catch (error) {
    if (!(error instanceof ApiError)) {
      throw error;
    }
    failure.textContent = errorText(error);
    return false;
  }
}

/**
 * Ask for the confirmation and promote the references of the selected images.
 * @param {Object} options - what to promote.
 * @param {{id: string, type: string}} options.project - the project and the annotation type worked on.
 * @param {Array<{id: string, label: Object|null, reference: Object|null}>} options.images - the selected images.
 * @param {Function} options.onDone - called with the ids that were promoted.
 */
export function startPromote({ project, images, onDone }) {
  const ids = images.filter(canPromote).map((image) => image.id);
  if (ids.length === 0) {
    showToast(t("ui.reference.promote.none"), { kind: "error" });
    return;
  }
  const texts = BOX_TYPES.has(project.type) ? BOX_TEXTS : LABEL_TEXTS;
  const failure = el("p", { class: "field-error", role: "alert" });
  const body = el(
    "div",
    { class: "form" },
    el("p", { text: t(texts.body, { count: ids.length, images: formatNumber(ids.length) }) }),
    el("p", { class: "muted", text: t(texts.effect) }),
    failure,
  );

  openDialog({
    title: t(texts.title, { count: ids.length }),
    body,
    actions: [{ label: t("ui.reference.promote.confirm"), kind: "primary", onClick: () => promote({ project, ids, texts, failure, onDone }) }],
  });
}
