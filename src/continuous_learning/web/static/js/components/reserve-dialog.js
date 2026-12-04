/**
 * "Keep to measure": a person who labels by hand has no imported dataset, so the images the models are measured on
 * come from the images she already labelled. Two ways, both on the Data page: keep the images selected in the grid,
 * or keep a share of all the labelled ones (drawn at random inside each class, so every class is measured). The
 * label of each image kept moves into its reference label: it stops teaching and measures. Right after the answer a
 * toast offers "Undo", which turns the reference labels back into the person's labels.
 * @module components/reserve-dialog
 */

import { ApiError, api, errorText } from "../shell/api.js";
import { openDialog } from "../shell/dialog.js";
import { el } from "../shell/dom.js";
import { formatNumber } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { showToast } from "../shell/toast.js";
import { typePath } from "../shell/types.js";

/** The shares offered, in percent of the labelled images of each class. */
const SHARES = [10, 20, 30, 40, 50];
const DEFAULT_SHARE = 20;
const UNDO_MS = 12000;

/**
 * Tell whether an image of the grid has a label of the person that can be kept to measure.
 * @param {{label: Object|null, boxes: number, reference: Object|null}} image - the image as the API gave it.
 * @returns {boolean} true when it has a class or boxes and no reference.
 */
export function canReserve(image) {
  return !image.reference && (Boolean(image.label) || image.boxes > 0);
}

/**
 * Turn the references of the images just kept back into the person's labels.
 * @param {{id: string, type: string}} project - the project and the annotation type.
 * @param {string[]} ids - the images kept.
 * @param {Function} onDone - called when they teach again.
 * @returns {Promise<void>} resolves when the answer is read.
 */
async function undo(project, ids, onDone) {
  try {
    const answer = await api(`${typePath(project.id, project.type)}/labels/promote`, { method: "POST", body: { image_ids: ids }, quiet: true });
    showToast(t("ui.reference.reserve.undone", { count: answer.updated.length, images: formatNumber(answer.updated.length) }), { kind: "ok" });
    onDone(answer.updated);
  } catch (error) {
    if (!(error instanceof ApiError)) {
      throw error;
    }
    showToast(errorText(error), { kind: "error" });
  }
}

/**
 * Send the request and say what happened.
 * @param {{id: string, type: string}} project - the project and the annotation type.
 * @param {{image_ids?: string[], percent?: number}} body - the images, or the share.
 * @param {Function} onDone - called with the ids kept, and again with the ids that taught again after an undo.
 * @returns {Promise<boolean>} false when the API refused (the dialog stays open) or nothing was kept.
 */
async function send(project, body, onDone) {
  const answer = await api(`${typePath(project.id, project.type)}/labels/reserve`, { method: "POST", body, quiet: true });
  const ids = answer.updated;
  if (ids.length === 0) {
    showToast(t(body.percent === undefined ? "ui.reference.reserve.none_selected" : "ui.reference.reserve.nothing"), { kind: "error" });
    return false;
  }
  showToast(t("ui.reference.reserve.done", { count: ids.length, images: formatNumber(ids.length) }), {
    kind: "ok",
    actionLabel: t("ui.reference.reserve.undo"),
    onAction: () => undo(project, ids, onDone),
    timeout: UNDO_MS,
  });
  onDone(ids);
  return true;
}

/**
 * Open the dialog with the body and a confirm button that sends the request.
 * @param {Object} options - what to show.
 * @param {string} options.title - the title.
 * @param {Node[]} options.nodes - the content of the body.
 * @param {Function} options.request - gives the body of the request when the person confirms.
 * @param {{id: string, type: string}} options.project - the project and the annotation type.
 * @param {Function} options.onDone - see `send`.
 */
function openReserve({ title, nodes, request, project, onDone }) {
  const failure = el("p", { class: "field-error", role: "alert" });
  const body = el("div", { class: "form" }, ...nodes, failure);
  openDialog({
    title,
    body,
    actions: [
      {
        label: t("ui.reference.reserve.confirm"),
        kind: "primary",
        onClick: async () => {
          failure.textContent = "";
          try {
            return (await send(project, request(), onDone)) ? undefined : false;
          } catch (error) {
            if (!(error instanceof ApiError)) {
              throw error;
            }
            failure.textContent = errorText(error);
            return false;
          }
        },
      },
    ],
  });
}

/**
 * Keep the labelled images selected in the grid.
 * @param {Object} options - what to keep.
 * @param {{id: string, type: string}} options.project - the project and the annotation type.
 * @param {Array<Object>} options.images - the selected images.
 * @param {Function} options.onDone - called with the ids kept (and with the ids that taught again after an undo).
 */
export function startReserveSelected({ project, images, onDone }) {
  const ids = images.filter(canReserve).map((image) => image.id);
  if (ids.length === 0) {
    showToast(t("ui.reference.reserve.none_selected"), { kind: "error" });
    return;
  }
  openReserve({
    title: t("ui.reference.reserve.title_selection", { count: ids.length }),
    nodes: [el("p", { text: t("ui.reference.reserve.body", { count: ids.length, images: formatNumber(ids.length) }) }), el("p", { class: "muted", text: t("ui.reference.reserve.effect") })],
    request: () => ({ image_ids: ids }),
    project,
    onDone,
  });
}

/**
 * Keep a share of all the labelled images, drawn at random inside each class.
 * @param {Object} options - what to keep.
 * @param {{id: string, type: string}} options.project - the project and the annotation type.
 * @param {Function} options.onDone - called with the ids kept (and with the ids that taught again after an undo).
 */
export function startReserveShare({ project, onDone }) {
  const select = el("select", { class: "input", id: "reserve-share" }, ...SHARES.map((value) => el("option", { value: String(value), text: `${formatNumber(value)}%` })));
  select.value = String(DEFAULT_SHARE);
  openReserve({
    title: t("ui.reference.reserve.title"),
    nodes: [
      el("div", { class: "field" }, el("label", { class: "field-label", for: "reserve-share", text: t("ui.reference.reserve.share") }), select, el("p", { class: "muted", text: t("ui.reference.reserve.share_help") })),
      el("p", { class: "muted", text: t("ui.reference.reserve.effect") }),
    ],
    request: () => ({ percent: Number(select.value) }),
    project,
    onDone,
  });
}
