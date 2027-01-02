/**
 * The review of suggestions shared by every shape kind: select, read and show, answer (Accept, Reject, Correct),
 * Accept all, Retry and Undo, each sent one at a time per image.
 *
 * What differs between boxes and polygons/masks comes from the adapter in `s.shape`: `key` (the list of the answer of
 * the API, `boxes` or `masks`), `render`, `describe`, `waiting`, `reachable` and `classIdOf` (the drawing and the
 * derived lists), `operation` (the answer built from what the person did), `refuse` (an answer that cannot go yet,
 * optional), `afterShow` (more drawing once the suggestions are in, optional), `words` (the keys of the texts) and
 * `notice` (the options of the toast that says the image changed).
 * @module components/review/review-answers
 */

import { ApiError, api, canRetry, errorText } from "../../shell/api.js";
import { t } from "../../shell/i18n.js";
import { dismissToastGroups, showToast } from "../../shell/toast.js";
import { levelText } from "../provenance-chip.js";
import { ANSWER_TOASTS, UNDO_TOAST_MS } from "../label/label-config.js";
import { forgetEdits } from "./review-edits.js";

/**
 * Make a suggestion the selected one. A suggestion the person changed keeps that change (it waits for an answer),
 * and selecting it again goes back to its Correct state.
 * @param {Object} s - the state of the review.
 * @param {string|null} id - its id, or null.
 * @param {boolean} [say=false] - true to say it through the live strip (walking with the keyboard).
 */
export function select(s, id, say = false) {
  s.editing = id !== null && s.edits.has(id);
  s.selectedId = id;
  s.hoverId = null;  // which suggestion the pointer would take changed with the selection
  s.shape.render(s);
  const item = s.items.find((entry) => entry.id === id);
  if (say && item) {
    s.announce(s.shape.describe(s, item));
  }
}

/**
 * Give the suggestion the next answer should go to after `id` leaves: the one after it, else the one before.
 * @param {Object} s - the state of the review.
 * @param {string} id - the suggestion answered.
 * @returns {string|null} its id, or null when none is left.
 */
export function following(s, id) {
  const rest = s.shape.reachable(s);
  const at = rest.findIndex((item) => item.id === id);
  const next = rest[at + 1] ?? rest[at - 1] ?? null;
  return next && next.id !== id ? next.id : null;
}

/**
 * Give the suggestions "Accept all in this image" answers: the Likely ones that are shown and not on their way.
 * @param {Object} s - the state of the review.
 * @returns {Object[]} the suggestions.
 */
export function acceptable(s) {
  return s.shape.waiting(s).filter((item) => item.level === "likely");
}

/**
 * Read the suggestions of an image again (after a conflict, an undo or a newer version) and show them.
 * @param {Object} s - the state of the review.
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
 * @param {Object} s - the state of the review.
 * @param {string} id - the image.
 * @param {Object|null} reading - the answer of the API, or null.
 */
function show(s, id, reading) {
  if (s.imageId() !== id) {
    return;
  }
  s.found = reading && reading.has_suggestion ? reading : null;
  s.items = s.found ? s.found[s.shape.key].map((item) => ({ ...item, pending: false })) : [];
  s.edits.clear();
  forgetEdits(s);
  s.hiddenIds = new Set([...s.hiddenIds].filter((hidden) => s.items.some((item) => item.id === hidden)));
  s.editing = false;
  s.selectedId = s.shape.reachable(s)[0]?.id ?? null;
  s.shape.render(s);
  s.shape.afterShow?.(s, id);
  if (s.selectedId !== null) {
    s.announce(s.shape.describe(s, s.shape.reachable(s)[0]));
  }
}

/**
 * Read and draw the suggestions of an image.
 * @param {Object} s - the state of the review.
 * @param {string} id - the image.
 * @returns {Promise<void>} resolves when they are drawn (nothing is drawn when the image changed meanwhile).
 */
export async function open(s, id) {
  const reading = await s.reader.load(id, s.revealed.has(id));
  show(s, id, reading);
}

/**
 * Give the name of the class an answer gives (the one the person chose, else the suggested one).
 * @param {Object} s - the state of the review.
 * @param {Object} item - the suggestion.
 * @param {Object} op - the answer.
 * @returns {string} the name, or the class id when the class is unknown.
 */
function nameOf(s, item, op) {
  return s.classOf(op.class_id ?? item.class_id)?.name ?? item.class_id;
}

/**
 * Show a toast with Undo after an answer was saved.
 * @param {Object} s - the state of the review.
 * @param {string} id - the image.
 * @param {string} text - what the toast says.
 */
function undoToast(s, id, text) {
  showToast(text, { kind: "ok", plain: true, group: ANSWER_TOASTS, actionLabel: t("ui.label.undo"), onAction: () => undo(s, id), timeout: UNDO_TOAST_MS });
}

/**
 * Write the toast of an answer to one suggestion, with Undo.
 * @param {Object} s - the state of the review.
 * @param {string} id - the image.
 * @param {Object} op - the answer sent.
 * @param {string} named - the name of the class.
 */
function say(s, id, op, named) {
  const words = s.shape.words;
  const key = op.action === "reject" ? words.rejected : op.action === "correct" || op.bbox ? words.corrected : words.accepted;
  undoToast(s, id, t(key, { name: named }));
}

/**
 * Tell whether an error says another version or another tab changed the image, and read it again.
 * @param {Object} s - the state of the review.
 * @param {string} id - the image.
 * @param {Error} error - what failed.
 * @returns {Promise<boolean>} true when the image was read again.
 */
async function stale(s, id, error) {
  if (!(error instanceof ApiError && (error.code === "suggestion_changed" || error.code === "label_conflict"))) {
    return false;
  }
  const words = s.shape.words;
  showToast(t(error.code === "suggestion_changed" ? words.changed : words.conflict), { kind: "warn", ...s.shape.notice });
  if (error.code === "suggestion_changed") {
    s.onChanged(error.params?.model ?? null);
  }
  await refresh(s, id);
  return true;
}

/**
 * Send answers (after the changes of the image waiting to be saved) and take the result.
 * @param {Object} s - the state of the review.
 * @param {string} id - the image.
 * @param {Object[]} group - the suggestions answered.
 * @param {Object[]} ops - the answers, one per suggestion.
 * @param {string|null} run - the run of the suggestions the person saw.
 * @param {boolean} batch - true for "Accept all in this image".
 * @returns {Promise<void>} resolves when the answer is saved or was put back.
 */
async function send(s, id, group, ops, run, batch) {
  const named = nameOf(s, group[0], ops[0]);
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
      s.shape.render(s);
    }
    if (batch) {
      undoToast(s, id, t(s.shape.words.acceptedAllDone, { count: group.length }));
    } else {
      say(s, id, ops[0], named);
    }
  } catch (error) {
    if (!(await stale(s, id, error))) {
      putBack(s, id, group, ops, run, batch, error);
    }
  }
}

/**
 * Put answers that did not reach the server back as suggestions, and say why (with Retry when it may work).
 * @param {Object} s - the state of the review.
 * @param {string} id - the image.
 * @param {Object[]} group - the suggestions answered.
 * @param {Object[]} ops - the answers.
 * @param {string|null} run - the run of the suggestions the person saw.
 * @param {boolean} batch - true for "Accept all in this image".
 * @param {Error} error - what failed.
 */
function putBack(s, id, group, ops, run, batch, error) {
  for (const item of group) {
    item.pending = false;
  }
  if (s.imageId() === id) {
    s.selectedId = group[0].id;
    s.shape.render(s);
  }
  const again = canRetry(error) ? { actionLabel: t("ui.retry"), onAction: () => retrySend(s, id, group, ops, run, batch) } : {};
  showToast(`${t("ui.review.not_saved")} ${errorText(error)}`, { kind: "error", plain: true, timeout: 0, ...again });
}

/**
 * Send answers again after they failed (Retry on the toast): the suggestions wait again and the request goes out.
 * @param {Object} s - the state of the review.
 * @param {string} id - the image.
 * @param {Object[]} group - the suggestions answered.
 * @param {Object[]} ops - the answers.
 * @param {string|null} run - the run of the suggestions the person saw.
 * @param {boolean} batch - true for "Accept all in this image".
 */
function retrySend(s, id, group, ops, run, batch) {
  for (const item of group) {
    item.pending = true;
  }
  s.shape.render(s);
  send(s, id, group, ops, run, batch);
}

/**
 * Queue a request after the ones of the same image already on their way.
 * @param {Object} s - the state of the review.
 * @param {string} id - the image.
 * @param {Function} task - sends the request.
 */
function chain(s, id, task) {
  s.chains.set(id, (s.chains.get(id) ?? Promise.resolve()).then(task));
}

/**
 * Wait until the answers already sent for an image reached the server (or came back refused).
 * @param {Object} s - the state of the review.
 * @param {string} id - the image.
 * @returns {Promise<void>} resolves when the last answer of the image is settled.
 */
export function settled(s, id) {
  return s.chains.get(id) ?? Promise.resolve();
}

/**
 * Give an answer the run of its own suggestion: the boxes of one image may come from a version and from a text.
 * @param {Object} op - the answer.
 * @param {Object} item - the suggestion answered (`run` when the server gave one).
 * @returns {Object} the answer, with `run` when the suggestion has one.
 */
function withRun(op, item) {
  return item.run ? { ...op, run: item.run } : op;
}

/**
 * Answer the selected suggestion: Accept (as it is on screen, so a changed one is `corrected`) or Reject.
 * @param {Object} s - the state of the review.
 * @param {boolean} reject - true for Reject.
 * @returns {boolean} true when there was a suggestion to answer.
 */
export function answer(s, reject) {
  const item = s.items.find((entry) => entry.id === s.selectedId);
  const id = s.imageId();
  if (!item || item.pending || id === null || s.shape.refuse?.(s, item, reject)) {
    return false;
  }
  const op = withRun(s.shape.operation(s, item, reject), item);
  item.pending = true;
  forgetEdits(s);  // the answer is what Undo takes back now
  const next = following(s, item.id);
  s.selectedId = next;
  s.editing = next !== null && s.edits.has(next);
  s.shape.render(s);
  const nextItem = s.items.find((entry) => entry.id === next);
  const words = s.shape.words;
  const done = t(reject ? words.rejected : words.accepted, { name: nameOf(s, item, op) });
  s.announce(nextItem ? t(words.next, { done, name: s.classOf(s.shape.classIdOf(s, nextItem))?.name ?? "", level: levelText(nextItem.level) }) : done);
  const run = s.found?.run ?? item.run ?? null;
  chain(s, id, () => send(s, id, [item], [op], run, false));
  return true;
}

/**
 * Accept every Likely suggestion that is shown (or every one shown, whatever its level), as they are, in one request
 * (`accepted_batch`: reviewed, not examples), with one toast and one Undo.
 * @param {Object} s - the state of the review.
 * @param {boolean} [every=false] - true for every suggestion the slider shows (Shift+A), false for the Likely ones
 *   (Mark complete).
 * @returns {number} how many suggestions were sent (0 when there is none to accept).
 */
export function acceptAll(s, every = false) {
  const id = s.imageId();
  const group = every ? s.shape.waiting(s) : acceptable(s);
  if (id === null || group.length === 0) {
    return 0;
  }
  for (const item of group) {
    item.pending = true;
    s.edits.delete(item.id);
  }
  s.editing = false;
  forgetEdits(s);
  s.selectedId = s.shape.reachable(s)[0]?.id ?? null;
  s.shape.render(s);
  const run = s.found?.run ?? group[0].run ?? null;
  const ops = group.map((item) => withRun({ id: item.id, action: "accept" }, item));
  chain(s, id, () => send(s, id, group, ops, run, true));
  s.announce(t(s.shape.words.acceptedAll, { count: group.length }));
  return group.length;
}

/**
 * Take back the last answer of an image (the server's undo of a review) and show its suggestion again; the
 * message of the answer closes.
 * @param {Object} s - the state of the review.
 * @param {string} id - the image.
 * @returns {Promise<void>} resolves when the image is drawn again.
 */
export async function undo(s, id) {
  dismissToastGroups([ANSWER_TOASTS]);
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
