/**
 * The suggestions of the selected images: a button of the selection bar (boxes, polygons and masks, in Suggestions to
 * review) that accepts or rejects every suggested box, mask or region of those images at once, Likely or Uncertain,
 * after one question. Each image is one write (accepted objects are `accepted_batch`: reviewed, never examples); an
 * image that changed meanwhile keeps its suggestions and is counted. Undo in the toast takes every write back while nobody changed the image since.
 * @module components/data/data-suggestions
 */

import { api } from "../../shell/api.js";
import { openDialog } from "../../shell/dialog.js";
import { el } from "../../shell/dom.js";
import { formatNumber } from "../../shell/format.js";
import { t } from "../../shell/i18n.js";
import { icon } from "../../shell/icons.js";
import { showToast } from "../../shell/toast.js";
import { isObjectType, typePath } from "../../shell/types.js";
import { readSelectedImages } from "../selected-images.js";
import { refreshData } from "./data-review.js";

/**
 * Add the button to the selection bar of a type of objects (the screen shows it in Suggestions to review).
 * @param {Object} s - the state of the page.
 */
export function buildSuggestionAnswers(s) {
  if (!isObjectType(s.project.type)) {
    return;
  }
  const label = t("ui.data.suggestions.button");
  const button = el("button", { type: "button", class: "btn btn-secondary btn-sm", id: "selection-suggestions", hidden: true }, icon("check"), el("span", { "data-i18n": "ui.data.suggestions.button", text: label }));
  button.addEventListener("click", () => openAnswers(s));
  s.q("#selection-bar").insertBefore(button, s.q("#selection-remove"));
}

/**
 * Show the button only where the selected images wait for an answer (Suggestions to review).
 * @param {Object} s - the state of the page.
 */
export function paintSuggestionAnswers(s) {
  const button = s.q("#selection-suggestions");
  if (button) {
    button.hidden = s.filter.kind !== "review";
  }
}

/**
 * Ask which answer every suggestion of the selected images gets.
 * @param {Object} s - the state of the page.
 */
function openAnswers(s) {
  const ids = s.grid.selectedIds();
  const status = el("p", { class: "muted", role: "status" });
  const body = el("div", { class: "form" }, el("p", { text: t("ui.data.suggestions.body") }), status);
  openDialog({
    title: t("ui.data.suggestions.title", { count: ids.length, images: formatNumber(ids.length) }),
    body,
    actions: [
      { label: t("ui.data.suggestions.reject"), kind: "secondary", onClick: () => answerAll(s, ids, "reject", status) },
      { label: t("ui.data.suggestions.accept"), kind: "primary", onClick: () => answerAll(s, ids, "accept", status) },
    ],
  });
}

/**
 * Answer every suggestion of one image in one write.
 * @param {string} base - the address of the annotation type.
 * @param {string} id - the image.
 * @param {"accept"|"reject"} action - the answer.
 * @returns {Promise<?{rev: number, count: number}>} the revision the write left and how many suggestions it answered, or
 *   null when the image had none (or changed meanwhile).
 */
async function answerImage(base, id, action) {
  try {
    const found = await api(`${base}/suggestions/${id}`, { quiet: true });
    const suggested = [...(found.boxes ?? []), ...(found.masks ?? [])];  // one of them is empty: boxes of detection, masks and regions of segmentation
    if (suggested.length === 0) {
      return null;
    }
    const ops = suggested.map((item) => ({ id: item.id, action }));
    const out = await api(`${base}/suggestions/${id}/review`, { method: "POST", body: { rev: found.rev, ops, batch: action === "accept", run: found.run ?? undefined }, quiet: true });
    return { rev: out.rev, count: suggested.length };
  } catch {
    return null;  // gone, changed by another tab, or a newer version: its suggestions stay
  }
}

/**
 * Answer the suggestions of the images one image after the other, saying how far it is, then tell the result.
 * @param {Object} s - the state of the page.
 * @param {string[]} ids - the selected images.
 * @param {"accept"|"reject"} action - the answer.
 * @param {HTMLElement} status - where the progress is told.
 * @returns {Promise<void>} resolves when every image was answered (the dialog then closes).
 */
async function answerAll(s, ids, action, status) {
  const images = await readSelectedImages(s.grid);
  if (images === null) {
    return;
  }
  const base = typePath(s.project.id, s.project.type);
  const written = [];
  let count = 0;
  for (const [index, image] of images.entries()) {
    status.textContent = t("ui.data.suggestions.running", { done: formatNumber(index), total: images.length, count: formatNumber(images.length) });
    const out = await answerImage(base, image.id, action);
    if (out) {
      written.push({ image_id: image.id, rev: out.rev });
      count += out.count;
    }
  }
  s.grid.removeIds(written.map((item) => item.image_id));  // answered: they leave Suggestions to review
  refreshData(s, false);
  tell(s, action, count, written, images.length - written.length);
}

/**
 * Tell what was answered, with Undo, and how many images kept their suggestions.
 * @param {Object} s - the state of the page.
 * @param {"accept"|"reject"} action - the answer.
 * @param {number} count - the suggestions answered.
 * @param {Array<{image_id: string, rev: number}>} written - the images written, with the revision each write left.
 * @param {number} left - the images that kept their suggestions (none, or changed meanwhile).
 */
function tell(s, action, count, written, left) {
  const done = t(action === "accept" ? "ui.data.suggestions.accepted" : "ui.data.suggestions.rejected", { count });
  const rest = left > 0 ? ` ${t("ui.data.suggestions.left", { count: left })}` : "";
  const undo = written.length > 0 ? { actionLabel: t("ui.label.undo"), onAction: () => undoAnswers(s, written) } : {};
  showToast(done + rest, { kind: written.length > 0 ? "ok" : "warn", plain: true, timeout: 10_000, ...undo });
}

/**
 * Take the answers back: every image written is pending review again, unless it changed since.
 * @param {Object} s - the state of the page.
 * @param {Array<{image_id: string, rev: number}>} written - the images written.
 * @returns {Promise<void>} resolves when the page is read again.
 */
async function undoAnswers(s, written) {
  let undone = 0;
  try {
    const out = await api(`${typePath(s.project.id, s.project.type)}/suggestions/undo-likely`, { method: "POST", body: { images: written }, quiet: true });
    undone = out.undone;
  } catch {
    /* the images keep their answers: the count says so */
  }
  showToast(t("ui.data.suggestions.undone", { count: undone }), { kind: undone > 0 ? "ok" : "warn", plain: true });
  refreshData(s);
}
