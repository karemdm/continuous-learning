/**
 * What a review does: selecting, showing, answering, accepting and undoing.
 * @module components/shapes/review-actions
 */

import { api, ApiError, canRetry, errorText } from "../../shell/api.js";
import { t } from "../../shell/i18n.js";
import { showToast } from "../../shell/toast.js";
import { levelText } from "../provenance-chip.js";
import { UNDO_TOAST_MS } from "../label/label-config.js";
import { anySet, onlyCrumb, rescaleSet, rgbaOfSet } from "./mask-fix-pixels.js";
import { classIdOf, reachable, waiting } from "./review-derived.js";
import { describe, loadFill, render } from "./review-draw.js";

/**
 * Make a suggestion the selected one.
 * @param {Object} s - the state of the editor.
 * @param {string|null} id - its id, or null.
 * @param {boolean} [say=false] - true to say it through the live strip (walking with the keyboard).
 */
export function select(s, id, say = false) {
  s.editing = id !== null && s.edits.has(id);
  s.selectedId = id;
  s.hoverId = null;
  render(s);
  const item = s.items.find((entry) => entry.id === id);
  if (say && item) {
    s.announce(describe(s, item));
  }
}

/**
 * Give the suggestion the next answer should go to after `id` leaves: the one after it, else the one before.
 * @param {Object} s - the state of the editor.
 * @param {string} id - the suggestion answered.
 * @returns {string|null} its id, or null when none is left.
 */
export function following(s, id) {
  const rest = reachable(s);
  const at = rest.findIndex((item) => item.id === id);
  const next = rest[at + 1] ?? rest[at - 1] ?? null;
  return next && next.id !== id ? next.id : null;
}

/**
 * Read the suggestions of an image again (after a conflict, an undo or a newer version) and show them.
 * @param {Object} s - the state of the editor.
 * @param {string} id - the image.
 * @returns {Promise<void>} resolves when they are shown.
 */
export async function refresh(s, id) {
  s.reader.forget(id);
  try {
    const out = await api(`${s.base}/labels/${id}`, { quiet: true });
    s.onSaved(id, s.session.adopt(id, out));
  } catch (error) {
    /* the screen keeps the state it has */
  }
  await open(s, id);
}

/**
 * Take the suggestions of the image into the layer.
 * @param {Object} s - the state of the editor.
 * @param {string} id - the image.
 * @param {Object|null} reading - the answer of the API, or null.
 */
function show(s, id, reading) {
  if (s.imageId() !== id) {
    return;
  }
  s.found = reading && reading.has_suggestion ? reading : null;
  s.items = s.found ? s.found.masks.map((mask) => ({ ...mask, pending: false })) : [];
  s.edits.clear();
  s.hiddenIds = new Set([...s.hiddenIds].filter((hidden) => s.items.some((item) => item.id === hidden)));
  s.editing = false;
  s.selectedId = reachable(s)[0]?.id ?? null;
  render(s);
  for (const item of s.items) {
    loadFill(s, id, item);
  }
  if (s.selectedId !== null) {
    s.announce(describe(s, reachable(s)[0]));
  }
}

/**
 * Read and draw the suggestions of an image.
 * @param {Object} s - the state of the editor.
 * @param {string} id - the image.
 * @returns {Promise<void>} resolves when they are drawn.
 */
export async function open(s, id) {
  const reading = await s.reader.load(id, s.revealed.has(id));
  show(s, id, reading);
}

/**
 * Write the pixels of a suggestion as a PNG of the size of the image, in base64 (white where set).
 * @param {Object} s - the state of the editor.
 * @param {Object} item - the suggestion, with its pixels read.
 * @returns {string} the PNG without the `data:` prefix.
 */
function pngOf(s, item) {
  const full = s.size.width > 1 ? s.size : item.setSize;
  const canvas = document.createElement("canvas");
  canvas.width = full.width;
  canvas.height = full.height;
  const pixels = rgbaOfSet(rescaleSet(item.set, item.setSize, full));
  canvas.getContext("2d").putImageData(new ImageData(pixels, full.width, full.height), 0, 0);
  return canvas.toDataURL("image/png").split(",")[1];
}

/**
 * Build the answer of the server for one suggestion from what the person did to it.
 * @param {Object} s - the state of the editor.
 * @param {Object} item - the suggestion.
 * @param {boolean} reject - true for Reject.
 * @returns {Object} `{id, action, class_id?, png?}`.
 */
function operation(s, item, reject) {
  if (reject) {
    return { id: item.id, action: "reject" };
  }
  const changedClass = s.edits.has(item.id) && s.edits.get(item.id) !== item.class_id;
  const painted = item.set && s.fix.touched(item);
  if (painted) {
    return { id: item.id, action: "correct", png: pngOf(s, item), ...(changedClass ? { class_id: s.edits.get(item.id) } : {}) };
  }
  return changedClass ? { id: item.id, action: "correct", class_id: s.edits.get(item.id) } : { id: item.id, action: "accept" };
}

/**
 * Write the toast of an answer, with Undo.
 * @param {Object} s - the state of the editor.
 * @param {string} id - the image.
 * @param {Object} op - the answer sent.
 * @param {string} named - the name of the class.
 */
function say(s, id, op, named) {
  const key = op.action === "reject" ? "ui.maskreview.rejected" : op.action === "correct" ? "ui.maskreview.corrected" : "ui.maskreview.accepted";
  showToast(t(key, { name: named }), { kind: "ok", plain: true, group: "review-answer", actionLabel: t("ui.label.undo"), onAction: () => undo(s, id), timeout: UNDO_TOAST_MS });
}

/**
 * Tell whether an error says another version or another tab changed the image, and read it again.
 * @param {Object} s - the state of the editor.
 * @param {string} id - the image.
 * @param {Error} error - what failed.
 * @returns {Promise<boolean>} true when the image was read again.
 */
async function stale(s, id, error) {
  if (!(error instanceof ApiError && (error.code === "suggestion_changed" || error.code === "label_conflict"))) {
    return false;
  }
  showToast(t(error.code === "suggestion_changed" ? "ui.maskreview.changed" : "ui.maskreview.conflict"), { kind: "warn" });
  if (error.code === "suggestion_changed") {
    s.onChanged(error.params?.model ?? null);
  }
  await refresh(s, id);
  return true;
}

/**
 * Send answers (after the changes of the image waiting to be saved) and take the result.
 * @param {Object} s - the state of the editor.
 * @param {string} id - the image.
 * @param {Object[]} group - the suggestions answered.
 * @param {Object[]} ops - the answers, one per suggestion.
 * @param {string|null} run - the run of the suggestions the person saw.
 * @param {boolean} batch - true for "Accept Likely in this image".
 * @returns {Promise<void>} resolves when the answer is saved or was put back.
 */
async function send(s, id, group, ops, run, batch) {
  try {
    await s.session.flush();
    const state = s.session.state(id) ?? (await s.session.load(id));
    const out = await api(`${s.base}/suggestions/${id}/review`, { method: "POST", body: { rev: state.rev, run, ops, ...(batch ? { batch: true } : {}) }, quiet: true });
    s.undoable.add(id);
    s.reader.forget(id);
    s.onSaved(id, s.session.adopt(id, out));
    if (s.imageId() === id) {
      const gone = new Set(group.map((item) => item.id));
      s.items = s.items.filter((entry) => !gone.has(entry.id));
      for (const item of group) {
        s.edits.delete(item.id);
      }
      render(s);
    }
    if (batch) {
      showToast(t("ui.maskreview.accepted_all.done", { count: group.length }), { kind: "ok", plain: true, group: "review-answer", actionLabel: t("ui.label.undo"), onAction: () => undo(s, id), timeout: UNDO_TOAST_MS });
    } else {
      say(s, id, ops[0], s.classOf(ops[0].class_id ?? group[0].class_id)?.name ?? group[0].class_id);
    }
  } catch (error) {
    if (await stale(s, id, error)) {
      return;
    }
    for (const item of group) {
      item.pending = false;
    }
    if (s.imageId() === id) {
      s.selectedId = group[0].id;
      render(s);
    }
    const again = canRetry(error) ? { actionLabel: t("ui.retry"), onAction: () => retrySend(s, id, group, ops, run, batch) } : {};
    showToast(`${t("ui.review.not_saved")} ${errorText(error)}`, { kind: "error", plain: true, timeout: 0, ...again });
  }
}

/**
 * Send an answer again after it failed (the toast offers it): the suggestions wait again and the request goes out.
 * @param {Object} s - the state of the editor.
 * @param {string} id - the image.
 * @param {Object[]} group - the suggestions answered.
 * @param {Object[]} ops - the operations sent.
 * @param {number} run - the number of the request.
 * @param {boolean} batch - true for Accept all.
 */
function retrySend(s, id, group, ops, run, batch) {
  for (const item of group) {
    item.pending = true;
  }
  render(s);
  send(s, id, group, ops, run, batch);
}

/**
 * Answer the selected suggestion: Accept (with the class the person chose, so a changed class is `corrected`) or Reject.
 * @param {Object} s - the state of the editor.
 * @param {boolean} reject - true for Reject.
 * @returns {boolean} true when there was a suggestion to answer.
 */
export function answer(s, reject) {
  const item = s.items.find((entry) => entry.id === s.selectedId);
  const id = s.imageId();
  if (!item || item.pending || id === null) {
    return false;
  }
  if (!reject && item.set && s.fix.touched(item) && (!anySet(item.set) || onlyCrumb(item.set, item.original))) {
    showToast(t(anySet(item.set) ? "ui.maskreview.fix.crumb" : "ui.maskreview.fix.empty"), { kind: "warn" });
    return false;
  }
  const op = operation(s, item, reject);
  item.pending = true;
  const next = following(s, item.id);
  s.selectedId = next;
  s.editing = next !== null && s.edits.has(next);
  render(s);
  const nextItem = s.items.find((entry) => entry.id === next);
  const named = s.classOf(op.class_id ?? item.class_id)?.name ?? item.class_id;
  const done = t(reject ? "ui.maskreview.rejected" : "ui.maskreview.accepted", { name: named });
  s.announce(nextItem ? t("ui.maskreview.next", { done, name: s.classOf(classIdOf(s, nextItem))?.name ?? "", level: levelText(nextItem.level) }) : done);
  const run = s.found?.run ?? item.run ?? null;
  s.chains.set(id, (s.chains.get(id) ?? Promise.resolve()).then(() => send(s, id, [item], [op], run, false)));
  return true;
}

/**
 * Give the suggestions "Accept Likely in this image" answers: the Likely ones that are shown and not on their way.
 * @param {Object} s - the state of the editor.
 * @returns {Object[]} the suggestions.
 */
export function acceptable(s) {
  return waiting(s).filter((item) => item.level === "likely");
}

/**
 * Accept every Likely suggestion that is shown, as they are, in one request (`accepted_batch`), with one Undo.
 * @param {Object} s - the state of the editor.
 * @returns {number} how many suggestions were sent (0 when there is none to accept).
 */
export function acceptAll(s) {
  const id = s.imageId();
  const group = acceptable(s);
  if (id === null || group.length === 0) {
    return 0;
  }
  for (const item of group) {
    item.pending = true;
    s.edits.delete(item.id);
  }
  s.editing = false;
  s.selectedId = reachable(s)[0]?.id ?? null;
  render(s);
  const run = s.found?.run ?? group[0].run ?? null;
  const ops = group.map((item) => ({ id: item.id, action: "accept" }));
  s.chains.set(id, (s.chains.get(id) ?? Promise.resolve()).then(() => send(s, id, group, ops, run, true)));
  s.announce(t("ui.maskreview.accepted_all", { count: group.length }));
  return group.length;
}

/**
 * Take back the last answer of an image (the server's undo of a review) and show its suggestion again.
 * @param {Object} s - the state of the editor.
 * @param {string} id - the image.
 * @returns {Promise<void>} resolves when the image is drawn again.
 */
export async function undo(s, id) {
  if (!s.undoable.has(id)) {
    showToast(t("ui.label.undo.nothing"));
    return;
  }
  s.undoable.delete(id);  // at once: a second press while this one is on its way has nothing left to take back (it would send a revision that is already old)
  await (s.chains.get(id) ?? Promise.resolve());
  try {
    await s.session.flush();
    const state = s.session.state(id) ?? (await s.session.load(id));
    const out = await api(`${s.base}/suggestions/${id}/undo`, { method: "POST", body: { rev: state.rev }, quiet: true });
    s.onSaved(id, s.session.adopt(id, out));
    s.announce(t("ui.label.undo.done"));
    s.reader.forget(id);
    await open(s, id);
  } catch (error) {
    s.undoable.add(id);
    showToast(t("ui.label.undo.failed", { reason: errorText(error) }), { kind: "error" });
    await refresh(s, id);
  }
}
