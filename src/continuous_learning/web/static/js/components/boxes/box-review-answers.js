/**
 * Answers to the suggested boxes: read them, accept, reject and correct them, Accept all, Retry and Undo, each sent one at a time per image.
 * @module components/boxes/box-review-answers
 */

import { ApiError, api, canRetry, errorText } from "../../shell/api.js";
import { t } from "../../shell/i18n.js";
import { showToast } from "../../shell/toast.js";
import { levelText } from "../provenance-chip.js";
import { UNDO_TOAST_MS } from "../label/label-config.js";
import { acceptable, classIdOf, following, reachable, sameBox } from "./box-review-state.js";
import { describe, render } from "./box-review-view.js";

/**
 * Read the suggestions of an image again (after a conflict, an undo or a newer model) and show them.
 * @param {Object} s - the state of the review (`createReviewState`).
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
 * @param {Object} s - the state of the review (`createReviewState`).
 * @param {string} id - the image.
 * @param {Object|null} reading - the answer of the API, or null.
 */
function show(s, id, reading) {
  if (s.imageId() !== id) {
    return;
  }
  s.found = reading && reading.has_suggestion ? reading : null;
  s.items = s.found ? s.found.boxes.map((box) => ({ ...box, pending: false })) : [];
  s.edits.clear();
  s.hiddenIds = new Set([...s.hiddenIds].filter((hidden) => s.items.some((item) => item.id === hidden)));
  s.editing = false;
  s.selectedId = reachable(s)[0]?.id ?? null;
  render(s);
  if (s.selectedId !== null) {
    s.announce(describe(s, reachable(s)[0]));
  }
}

/**
 * Read and draw the suggestions of an image.
 * @param {Object} s - the state of the review (`createReviewState`).
 * @param {string} id - the image.
 * @returns {Promise<void>} resolves when they are drawn (nothing is drawn when the image changed meanwhile).
 */
export async function open(s, id) {
  const reading = await s.reader.load(id, s.revealed.has(id));
  show(s, id, reading);
}

/**
 * Build the answer of the server for one suggestion from what the person did to it.
 * @param {Object} s - the state of the review (`createReviewState`).
 * @param {Object} item - the suggestion.
 * @param {boolean} reject - true for Reject.
 * @returns {Object} `{id, action, class_id?, bbox?}`.
 */
function operation(s, item, reject) {
  if (reject) {
    return { id: item.id, action: "reject" };
  }
  const edit = s.edits.get(item.id);
  const changedClass = edit && edit.class_id !== item.class_id;
  const moved = edit && !sameBox(edit.bbox, item.bbox);
  return {
    id: item.id,
    action: changedClass ? "correct" : "accept",
    ...(changedClass ? { class_id: edit.class_id } : {}),
    ...(moved ? { bbox: edit.bbox } : {}),
  };
}

/**
 * Write the toast of an answer, with Undo.
 * @param {Object} s - the state of the review (`createReviewState`).
 * @param {string} id - the image.
 * @param {Object} op - the answer sent.
 * @param {string} named - the name of the class of the box.
 */
export function say(s, id, op, named) {
  const key = op.action === "reject" ? "ui.review.rejected" : op.action === "correct" || op.bbox ? "ui.boxreview.corrected" : "ui.review.accepted";
  showToast(t(key, { name: named }), { kind: "ok", plain: true, group: "review-answer", actionLabel: t("ui.label.undo"), onAction: () => undo(s, id), timeout: UNDO_TOAST_MS });
}

/**
 * Send one answer (after the changes of the image waiting to be saved) and take its result.
 * @param {Object} s - the state of the review (`createReviewState`).
 * @param {string} id - the image.
 * @param {Object} item - the suggestion.
 * @param {Object} op - the answer.
 * @param {string|null} run - the run of the suggestion the person saw.
 * @returns {Promise<void>} resolves when the answer is saved or was put back.
 */
async function send(s, id, item, op, run) {
  const named = s.classOf(op.class_id ?? item.class_id)?.name ?? item.class_id;
  try {
    await s.session.flush();
    const state = s.session.state(id) ?? (await s.session.load(id));
    const out = await api(`${s.base}/suggestions/${id}/review`, { method: "POST", body: { rev: state.rev, run, ops: [op] }, quiet: true });
    s.undoable.add(id);
    s.reader.forget(id);
    s.onSaved(id, s.session.adopt(id, out));
    if (s.imageId() === id) {
      s.items = s.items.filter((entry) => entry.id !== item.id);
      s.edits.delete(item.id);
      render(s);
    }
    say(s, id, op, named);
  } catch (error) {
    await failed(s, id, item, op, run, error);
  }
}

/**
 * Put an answer that did not reach the server back as a suggestion, and say why.
 * @param {Object} s - the state of the review (`createReviewState`).
 * @param {string} id - the image.
 * @param {Object} item - the suggestion.
 * @param {Object} op - the answer.
 * @param {string|null} run - the run of the suggestion the person saw.
 * @param {Error} error - what failed.
 * @returns {Promise<void>} resolves when the image is drawn again.
 */
async function failed(s, id, item, op, run, error) {
  if (error instanceof ApiError && (error.code === "suggestion_changed" || error.code === "label_conflict")) {
    showToast(t(error.code === "suggestion_changed" ? "ui.boxreview.changed" : "ui.boxreview.conflict"), { kind: "warn", group: "review-notice" });
    if (error.code === "suggestion_changed") {
      s.onChanged(error.params?.model ?? null);
    }
    await refresh(s, id);
    return;
  }
  item.pending = false;
  if (s.imageId() === id) {
    s.selectedId = item.id;
    render(s);
  }
  const again = canRetry(error) ? { actionLabel: t("ui.retry"), onAction: () => retryOne(s, id, item, op, run) } : {};
  showToast(`${t("ui.review.not_saved")} ${errorText(error)}`, { kind: "error", plain: true, timeout: 0, ...again });
}

/**
 * Send an answer again after it failed (Retry on the toast): the suggestion waits again.
 * @param {Object} s - the state of the review (`createReviewState`).
 * @param {string} id - the image.
 * @param {Object} item - the suggestion.
 * @param {Object} op - the answer.
 * @param {string|null} run - the run of the suggestion the person saw.
 */
function retryOne(s, id, item, op, run) {
  send(s, id, item, op, run);
  item.pending = true;
  render(s);
}

/**
 * Answer the selected suggestion: Accept (as it is on screen, so a moved or reclassified box is `corrected`) or Reject.
 * @param {Object} s - the state of the review (`createReviewState`).
 * @param {boolean} reject - true for Reject.
 * @returns {boolean} true when there was a suggestion to answer.
 */
export function answer(s, reject) {
  const item = s.items.find((entry) => entry.id === s.selectedId);
  const id = s.imageId();
  if (!item || item.pending || id === null) {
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
  s.announce(nextItem ? t("ui.boxreview.next", { done: t(reject ? "ui.review.rejected" : "ui.review.accepted", { name: named }), name: s.classOf(classIdOf(s, nextItem))?.name ?? "", level: levelText(nextItem.level) }) : t(reject ? "ui.review.rejected" : "ui.review.accepted", { name: named }));
  const run = s.found?.run ?? item.run ?? null;
  s.chains.set(id, (s.chains.get(id) ?? Promise.resolve()).then(() => send(s, id, item, op, run)));
  return true;
}

/**
 * Accept every Likely suggestion that is shown, as they are, in one request (`accepted_batch`: reviewed, not
 * examples), with one toast and one Undo.
 * @param {Object} s - the state of the review (`createReviewState`).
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
  s.chains.set(id, (s.chains.get(id) ?? Promise.resolve()).then(() => sendAll(s, id, group, run)));
  s.announce(t("ui.boxreview.accepted_all", { count: group.length }));
  return group.length;
}

/**
 * Send "Accept all" for an image and take its result.
 * @param {Object} s - the state of the review (`createReviewState`).
 * @param {string} id - the image.
 * @param {Object[]} group - the suggestions answered.
 * @param {string|null} run - the run of the suggestions the person saw.
 * @returns {Promise<void>} resolves when the answer is saved or was put back.
 */
async function sendAll(s, id, group, run) {
  try {
    await s.session.flush();
    const state = s.session.state(id) ?? (await s.session.load(id));
    const ops = group.map((item) => ({ id: item.id, action: "accept" }));
    const out = await api(`${s.base}/suggestions/${id}/review`, { method: "POST", body: { rev: state.rev, run, batch: true, ops }, quiet: true });
    s.undoable.add(id);
    s.reader.forget(id);
    s.onSaved(id, s.session.adopt(id, out));
    if (s.imageId() === id) {
      const gone = new Set(group.map((item) => item.id));
      s.items = s.items.filter((entry) => !gone.has(entry.id));
      render(s);
    }
    showToast(t("ui.boxreview.accepted_all.done", { count: group.length }), { kind: "ok", plain: true, group: "review-answer", actionLabel: t("ui.label.undo"), onAction: () => undo(s, id), timeout: UNDO_TOAST_MS });
  } catch (error) {
    if (error instanceof ApiError && (error.code === "suggestion_changed" || error.code === "label_conflict")) {
      showToast(t(error.code === "suggestion_changed" ? "ui.boxreview.changed" : "ui.boxreview.conflict"), { kind: "warn", group: "review-notice" });
      if (error.code === "suggestion_changed") {
        s.onChanged(error.params?.model ?? null);
      }
      await refresh(s, id);
      return;
    }
    for (const item of group) {
      item.pending = false;
    }
    if (s.imageId() === id) {
      s.selectedId = group[0].id;
      render(s);
    }
    const again = canRetry(error) ? { actionLabel: t("ui.retry"), onAction: () => retryAll(s, id, group, run) } : {};
    showToast(`${t("ui.review.not_saved")} ${errorText(error)}`, { kind: "error", plain: true, timeout: 0, ...again });
  }
}

/**
 * Send "Accept all" again after it failed (Retry on the toast): the suggestions wait again.
 * @param {Object} s - the state of the review (`createReviewState`).
 * @param {string} id - the image.
 * @param {Object[]} group - the suggestions answered.
 * @param {string|null} run - the run of the suggestions the person saw.
 */
function retryAll(s, id, group, run) {
  for (const item of group) {
    item.pending = true;
  }
  render(s);
  sendAll(s, id, group, run);
}

/**
 * Take back the last answer of an image (the server's undo of a review) and show its suggestion again.
 * @param {Object} s - the state of the review (`createReviewState`).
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
