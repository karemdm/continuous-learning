/**
 * "Keep to measure": a person who labels by hand has no imported dataset, so the images the models are measured on
 * come from the images she already labelled. Two ways, both on the Data page: keep the images selected in the grid,
 * or keep a share of all the labelled ones (drawn at random inside each class, so every class is measured). The
 * label of each image kept moves into its reference label: it stops teaching and measures. Right after the answer a
 * toast offers "Undo", which turns the reference labels back into the person's labels.
 *
 * While the share is chosen the dialog reads what it would keep (the same draw the server makes) and says it with
 * the numbers per class; when a class would have fewer images kept to measure than its measure needs, it says so
 * before anything is kept, not after a learning. Besides the shares offered, "Other" opens a field for a typed share:
 * a whole number from `SHARE_MIN` to `SHARE_MAX` (the same bounds the server checks), said wrong under the field.
 * @module components/reserve-dialog
 */

import { ApiError, api, errorText, report } from "../shell/api.js";
import { openDialog } from "../shell/dialog.js";
import { el } from "../shell/dom.js";
import { formatList, formatNumber } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { showToast } from "../shell/toast.js";
import { typePath } from "../shell/types.js";
import { answersInPieces, sendInPieces } from "./selected-images.js";

/** The shares offered, in percent of the labelled images of each class. */
const SHARES = [10, 20, 30, 40, 50];
const DEFAULT_SHARE = 20;
/** The bounds of a typed share, in percent (the server refuses the rest). */
const SHARE_MIN = 5;
const SHARE_MAX = 90;
const OTHER = "other";
const UNDO_MS = 12000;

/**
 * Tell whether an image of the grid has a label of the person that can be kept to measure, as the server decides: an
 * image that holds an object nobody confirmed (a model made it, or a track filled or followed it) cannot.
 * @param {{label: Object|null, boxes: number, held?: number, reference: Object|null}} image - the image as the API
 *   gave it.
 * @returns {boolean} true when it has a class or boxes, no reference and no object held.
 */
export function canReserve(image) {
  return !image.reference && !((image.held ?? 0) > 0) && (Boolean(image.label) || image.boxes > 0);
}

/**
 * Read a typed share.
 * @param {string} text - what the person typed.
 * @returns {number|null} the share, or null when it is not a whole number from `SHARE_MIN` to `SHARE_MAX`.
 */
export function parseShare(text) {
  const value = String(text).trim();
  if (!/^\d+$/.test(value)) {
    return null;
  }
  const share = Number(value);
  return share >= SHARE_MIN && share <= SHARE_MAX ? share : null;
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
    const updated = await sendInPieces(ids, async (piece) => (await api(`${typePath(project.id, project.type)}/labels/promote`, { method: "POST", body: { image_ids: piece }, quiet: true })).updated);
    showToast(t("ui.reference.reserve.undone", { count: updated.length, images: formatNumber(updated.length) }), { kind: "ok" });
    onDone(updated);
  } catch (error) {
    report(error);
  }
}

/**
 * Say which images of a selection stayed examples because each would have taken the last image of a class, and how
 * many the server refused (they hold an object nobody confirmed).
 * @param {Array<{code: string, params?: Object}>} failed - the failures of the answers.
 * @param {Array<{id: string, name: string}>} classes - the classes of the type.
 * @returns {string} the sentence, or "" when none stayed for that reason.
 */
export function keptBackText(failed, classes) {
  const last = failed.filter((item) => item.code === "last_example");
  const refused = failed.filter((item) => item.code === "not_reservable").length;
  const parts = refused > 0 ? [t("ui.reference.reserve.refused", { count: refused, images: formatNumber(refused) })] : [];
  if (last.length === 0) {
    return parts.join(" ");
  }
  const names = Object.fromEntries(classes.map((item) => [item.id, item.name]));
  const named = [...new Set(last.map((item) => names[item.params?.class] ?? item.params?.class))];
  return [t("ui.reference.reserve.kept_back", { count: last.length, images: formatNumber(last.length), classes: formatList(named) }), ...parts].join(" ");
}

/**
 * Send the request and say what happened.
 * @param {{id: string, type: string, classes?: Array<{id: string, name: string}>}} project - the project, the
 *   annotation type and its classes.
 * @param {{image_ids?: string[], percent?: number}} body - the images, or the share.
 * @param {Function} onDone - called with the ids kept, and again with the ids that taught again after an undo.
 * @returns {Promise<boolean>} false when the API refused (the dialog stays open) or nothing was kept.
 */
async function send(project, body, onDone) {
  const reserve = (piece) => api(`${typePath(project.id, project.type)}/labels/reserve`, { method: "POST", body: piece, quiet: true });
  const answers = body.image_ids ? await answersInPieces(body.image_ids, (piece) => reserve({ image_ids: piece })) : [await reserve(body)];
  const ids = answers.flatMap((answer) => answer.updated);
  const keptBack = keptBackText(answers.flatMap((answer) => answer.failed ?? []), project.classes ?? []);
  if (ids.length === 0) {
    const none = t(body.percent === undefined ? "ui.reference.reserve.none_selected" : "ui.reference.reserve.nothing");
    showToast(keptBack || none, { kind: "error" });
    return false;
  }
  const done = t("ui.reference.reserve.done", { count: ids.length, images: formatNumber(ids.length) });
  showToast(keptBack ? `${done} ${keptBack}` : done, {
    kind: "ok",
    actionLabel: t("ui.reference.reserve.undo"),
    onAction: () => undo(project, ids, onDone),
    timeout: UNDO_MS,
  });
  onDone(ids);
  return true;
}

/**
 * Write what a share would keep: how many images of each class and, when some class would stay below the floor of
 * its measure, which ones.
 * @param {{images: number, per_class: Object<string, number>, kept: Object<string, number>, floor: number|null}} preview -
 *   the answer of `labels/reserve/preview`.
 * @param {Object<string, string>} names - the name of each class id, in the order of the classes.
 * @returns {{text: string, short: string[]}} the sentence of the counts and the names of the classes that would
 *   have too few images kept to measure (none when the type has no floor or every class reaches it).
 */
export function shareSummary(preview, names) {
  const name = (id) => names[id] ?? id;
  if (preview.images === 0) {
    return { text: t("ui.reference.reserve.preview_nothing"), short: [] };
  }
  const order = [...Object.keys(names), ...Object.keys(preview.per_class).filter((id) => !(id in names))];
  const parts = order.filter((id) => preview.per_class[id] > 0).map((id) => `${name(id)}: ${formatNumber(preview.per_class[id])}`);
  const text = t("ui.reference.reserve.preview", { count: preview.images, images: formatNumber(preview.images), classes: parts.join(", ") });
  if (preview.floor === null) {
    return { text, short: [] };
  }
  const kept = (id) => preview.kept[id] ?? 0;
  const short = [...order, ...Object.keys(preview.kept).filter((id) => !order.includes(id))].filter((id) => kept(id) > 0 && kept(id) < preview.floor).map(name);
  return { text, short };
}

/**
 * Turn "Keep" of the dialog of a place on or off.
 * @param {HTMLElement} host - a place inside the dialog.
 * @param {boolean} on - whether "Keep" can be pressed.
 */
function allowKeep(host, on) {
  const keep = host.closest(".dialog")?.querySelector(".dialog-foot .btn-primary");
  if (keep) {
    keep.disabled = !on;
  }
}

/**
 * Read what the share chosen would keep and write it under the field; "Keep" is off while it would keep nothing.
 * @param {HTMLElement} host - the place of the sentences (`aria-live`).
 * @param {{id: string, type: string, classes?: Array<{id: string, name: string}>}} project - the project and the type.
 * @param {number} percent - the share chosen.
 * @returns {Promise<void>} resolves when it is written (nothing is written when it cannot be read).
 */
async function showShare(host, project, percent) {
  host.dataset.percent = String(percent);
  let preview;
  try {
    preview = await api(`${typePath(project.id, project.type)}/labels/reserve/preview?percent=${percent}`, { quiet: true });
  } catch {
    host.replaceChildren();
    allowKeep(host, true);
    return;
  }
  if (host.dataset.percent !== String(percent)) {
    return;  // another share was chosen while this one was read
  }
  const names = Object.fromEntries((project.classes ?? []).map((item) => [item.id, item.name]));
  const { text, short } = shareSummary(preview, names);
  const warning = short.length > 0 ? el("p", { class: "notice-inline", text: t("ui.reference.reserve.too_few", { floor: formatNumber(preview.floor), classes: formatList(short) }) }) : null;
  const enough = preview.floor !== null && preview.images > 0 && short.length === 0 ? el("p", { class: "muted", text: t("ui.reference.reserve.enough", { floor: formatNumber(preview.floor) }) }) : null;
  host.replaceChildren(...[el("p", { text }), warning, enough].filter(Boolean));
  allowKeep(host, preview.images > 0);  // the sentence above already says why nothing would be kept
}

/**
 * Send the request of the form when the person confirms.
 * @param {Object} options - what to send and where to show a refusal.
 * @param {Function} options.request - gives the body of the request, or null when the form is wrong.
 * @param {{id: string, type: string}} options.project - the project and the annotation type.
 * @param {Function} options.onDone - see `send`.
 * @param {HTMLElement} options.failure - the line that shows the refusal.
 * @returns {Promise<boolean|undefined>} false (keeps the dialog open) when the form is wrong or the API refused.
 */
async function confirmReserve({ request, project, onDone, failure }) {
  failure.textContent = "";
  const body = request();
  if (body === null) {
    return false;  // the field says what is wrong
  }
  try {
    return (await send(project, body, onDone)) ? undefined : false;
  } catch (error) {
    if (!(error instanceof ApiError)) {
      throw error;
    }
    failure.textContent = errorText(error);
    return false;
  }
}

/**
 * Open the dialog with the body and a confirm button that sends the request.
 * @param {Object} options - what to show.
 * @param {string} options.title - the title.
 * @param {Node[]} options.nodes - the content of the body.
 * @param {Function} options.request - gives the body of the request when the person confirms, or null when the
 *   form is wrong (the dialog stays open).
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
        onClick: () => confirmReserve({ request, project, onDone, failure }),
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
  const chosen = images.filter(canReserve);
  const ids = chosen.map((image) => image.id);
  if (ids.length === 0) {
    showToast(t("ui.reference.reserve.none_selected"), { kind: "error" });
    return;
  }
  const started = chosen.filter((image) => image.status === "in_progress").length;
  const partial = started > 0 ? el("p", { class: "notice-inline", text: t("ui.reference.reserve.in_progress", { count: started, images: formatNumber(started) }) }) : null;
  openReserve({
    title: t("ui.reference.reserve.title_selection", { count: ids.length }),
    nodes: [
      el("p", { text: t("ui.reference.reserve.body", { count: ids.length, images: formatNumber(ids.length) }) }),
      el("p", { text: t("ui.reference.reserve.keeps_one") }),
      partial,
      el("p", { class: "muted", text: t("ui.reference.reserve.effect") }),
    ].filter(Boolean),
    request: () => ({ image_ids: ids }),
    project,
    onDone,
  });
}

/**
 * Give the share chosen in the field, saying under the typed box what is wrong with a typed one.
 * @param {{select: HTMLSelectElement, typed: HTMLInputElement, error: HTMLElement}} form - the controls of the field.
 * @returns {number|null} the share, or null when the typed one is wrong.
 */
function readShare(form) {
  if (form.select.value !== OTHER) {
    return Number(form.select.value);
  }
  const value = parseShare(form.typed.value);
  form.error.textContent = value === null ? t("ui.reference.reserve.typed_invalid", form.range) : "";
  form.typed.setAttribute("aria-invalid", String(value === null));
  return value;
}

/**
 * Write what the share chosen would keep, or nothing while the typed share is wrong.
 * @param {Object} form - the controls of the field (see `readShare`).
 * @param {HTMLElement} preview - the place of what the share would keep.
 * @param {{id: string, type: string}} project - the project and the annotation type.
 */
function refreshShare(form, preview, project) {
  const value = readShare(form);
  if (value === null) {
    preview.replaceChildren();
    delete preview.dataset.percent;
    return;
  }
  showShare(preview, project, value);
}

/**
 * Follow a choice of the list: "Other" opens the typed box (with the default share in it the first time).
 * @param {Object} form - the controls of the field (see `readShare`).
 * @param {HTMLElement} preview - the place of what the share would keep.
 * @param {{id: string, type: string}} project - the project and the annotation type.
 */
function chooseShare(form, preview, project) {
  const other = form.select.value === OTHER;
  form.box.hidden = !other;
  if (other && form.typed.value === "") {
    form.typed.value = String(DEFAULT_SHARE);
  }
  refreshShare(form, preview, project);
  if (other) {
    form.typed.focus();
  }
}

/**
 * Give the body of the request of the share chosen.
 * @param {Object} form - the controls of the field (see `readShare`).
 * @returns {{percent: number}|null} the body, or null when the typed share is wrong.
 */
function shareBody(form) {
  const percent = readShare(form);
  return percent === null ? null : { percent };
}

/**
 * Build the field of the share: the shares offered, "Other", and the box of a typed share shown with "Other".
 * @param {HTMLElement} preview - the place of what the share would keep.
 * @param {{id: string, type: string}} project - the project and the annotation type.
 * @returns {{field: HTMLElement, form: Object}} the field and its controls (see `readShare`).
 */
function shareField(preview, project) {
  const options = SHARES.map((value) => el("option", { value: String(value), text: `${formatNumber(value)}%` }));
  const select = el("select", { class: "input", id: "reserve-share", "aria-describedby": "reserve-preview" }, ...options, el("option", { value: OTHER, text: t("ui.reference.reserve.other") }));
  select.value = String(DEFAULT_SHARE);
  const range = { min: formatNumber(SHARE_MIN), max: formatNumber(SHARE_MAX) };
  const typed = el("input", { class: "input reserve-typed", id: "reserve-typed", type: "number", inputmode: "numeric", min: String(SHARE_MIN), max: String(SHARE_MAX), step: "1", "aria-describedby": "reserve-typed-error reserve-preview" });
  const error = el("p", { class: "field-error", id: "reserve-typed-error", role: "alert" });
  const box = el("div", { class: "reserve-other", hidden: true }, el("label", { class: "field-label", for: "reserve-typed", text: t("ui.reference.reserve.typed", range) }), typed, error);
  const form = { select, typed, error, box, range };
  select.addEventListener("change", () => chooseShare(form, preview, project));
  typed.addEventListener("input", () => refreshShare(form, preview, project));
  const field = el("div", { class: "field" }, el("label", { class: "field-label", for: "reserve-share", text: t("ui.reference.reserve.share") }), select, box, el("p", { class: "muted", text: t("ui.reference.reserve.share_help") }));
  return { field, form };
}

/**
 * Keep a share of all the labelled images, drawn at random inside each class.
 * @param {Object} options - what to keep.
 * @param {{id: string, type: string}} options.project - the project and the annotation type.
 * @param {Function} options.onDone - called with the ids kept (and with the ids that taught again after an undo).
 */
export function startReserveShare({ project, onDone }) {
  const preview = el("div", { class: "reserve-preview", id: "reserve-preview", "aria-live": "polite" });
  const { field, form } = shareField(preview, project);
  showShare(preview, project, DEFAULT_SHARE);
  openReserve({
    title: t("ui.reference.reserve.title"),
    nodes: [field, preview, el("p", { class: "muted", text: t("ui.reference.reserve.effect") })],
    request: () => shareBody(form),
    project,
    onDone,
  });
}
