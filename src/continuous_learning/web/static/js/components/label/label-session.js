/**
 * The writes of the Label screen: reading the label of an image (to know its `rev`), setting or clearing its class,
 * answering its suggestion (accept, correct or reject, `POST .../suggestions/{id}/review`), undoing, redoing what
 * an undo took back (a new change forgets it), and saying whether everything is saved. The undo of an answer is `POST .../suggestions/{id}/undo`: the image is pending
 * review again.
 *
 * Every write goes through one queue, so quick key presses never overlap and an undo always sees what the
 * writes before it did. Each write sends the `rev` it saw; when someone else changed the label in the meantime
 * (another tab) the API answers 409 and the outcome is `conflict` with the label that is there now, so the page can
 * ask what to do. The page draws the change at once (optimistic) and corrects itself from the outcome.
 * @module components/label/label-session
 */

import { ApiError, api } from "../../shell/api.js";
import { CLASSIFICATION, typePath } from "../../shell/types.js";
import { undoBatch } from "../boxes/box-batch.js";

const UNDO_MAX = 50;

/**
 * @typedef {Object} LabelInfo
 * @property {number} rev - the revision to send with the next write.
 * @property {string|null} classId - the class of the image, or null.
 * @property {string|null} source - how the class was set (`human`, ...), or null.
 * @property {string|null} at - when it was set (ISO 8601), or null.
 * @property {string|null} via - `batch` when it came from a selection, else null.
 * @property {Object|null} [origin] - for a label made from a suggestion, the suggestion seen (`{model, level, class}`).
 * @property {Object|null} [updated] - who, when and how (`via`) of the last change, or null.
 * @property {Object[]} [history] - the classes the image had before, oldest first (`replaced_at`, `replaced_by`, ...).
 * @property {string[]} [classes] - every class of the image (several in a project with several classes per image).
 * @property {boolean} [complete] - marked complete: with no class, "none of these".
 */

/**
 * Turn the answer of the label API into a LabelInfo.
 * @param {Object} out - `{rev, class_id, source, image_classes}` as the API gives it.
 * @returns {LabelInfo} the label.
 */
function fromApi(out) {
  const [first] = out.image_classes ?? [];
  return {
    rev: out.rev,
    classId: out.class_id ?? null,
    source: out.source ?? null,
    at: first?.at ?? null,
    via: first?.via ?? null,
    origin: first?.from ?? null,
    updated: out.updated ?? null,
    history: out.history ?? [],
    rejected: out.rejected ?? [],
    classes: (out.image_classes ?? []).map((item) => item.class_id),
    complete: out.complete === true,
  };
}

/**
 * Turn the label stored in `params.current` of a conflict into a LabelInfo.
 * @param {Object} raw - the label as stored (`{rev, image_classes: [{class, source, at, via}]}`).
 * @returns {LabelInfo} the label.
 */
function fromStored(raw) {
  const [first] = raw.image_classes ?? [];
  return {
    rev: raw.rev ?? 0,
    classId: first?.class ?? null,
    source: first?.source ?? null,
    at: first?.at ?? null,
    via: first?.via ?? null,
    origin: first?.from ?? null,
    updated: raw.updated ?? null,
    history: raw.history ?? [],
    classes: (raw.image_classes ?? []).map((item) => item.class),
    complete: raw.complete === true,
  };
}

/**
 * @typedef {Object} Change
 * @property {string} imageId - the image.
 * @property {string|null} before - the class it had before.
 * @property {string|null} [after] - the class it was given (a label).
 * @property {string[]|null} [setBefore] - the classes it had before a change of its set (null: no label).
 * @property {string[]|null} [setAfter] - the classes the change of its set gave (null: no label).
 * @property {"human"|"corrected"|"confirmed"} [source] - how the person decided (a label).
 * @property {boolean} [review] - an answer to the suggestion.
 * @property {"accept"|"correct"|"reject"} [action] - the answer.
 * @property {string|null} [classId] - the class chosen instead, for `correct`.
 * @property {Array<{image_id: string, rev: number}>} [batch] - the images an "Accept as they are" wrote.
 * @property {Object} [check] - a label confirmed in "Check labels" (the page takes the check back).
 */

/**
 * Keep a change on the undo stack (the oldest ones go past the limit).
 * @param {SessionState} state - the session.
 * @param {Change} change - the change.
 */
function keepChange(state, change) {
  state.undoStack.push(change);
  state.undoStack.splice(0, Math.max(0, state.undoStack.length - UNDO_MAX));
}

/**
 * Keep a label confirmed in "Check labels" on the undo stack, so Ctrl + Z takes the check back in its turn (the page
 * takes it back; `takeChange` takes it off for the Undo of its message).
 * @param {SessionState} state - the session.
 * @param {Object} check - what the page needs to take it back.
 */
function keepCheck(state, check) {
  state.redoStack.length = 0;
  keepChange(state, { check });
}

/**
 * Take a change off the undo stack wherever it is (the Undo of its message).
 * @param {SessionState} state - the session.
 * @param {Function} test - `(change) => boolean`, true for the change.
 * @returns {boolean} true when it was still there (not undone yet).
 */
function takeChange(state, test) {
  const at = state.undoStack.findIndex(test);
  if (at >= 0) {
    state.undoStack.splice(at, 1);
  }
  return at >= 0;
}

/**
 * @typedef {Object} SessionState
 * @property {string} base - the API path of the annotation type of the project.
 * @property {Map<string, LabelInfo>} known - the labels seen, by image id.
 * @property {Array<Change>} undoStack - what can be undone, last last.
 * @property {Array<Change>} redoStack - what an undo took back and can be done again, last last.
 * @property {Promise<void>} tail - the end of the queue of writes.
 * @property {number} pending - the writes queued and not finished.
 * @property {number} changes - how many writes were queued so far: a read that began before one is out of date when it ends.
 * @property {Function} onSave - called with `"saving"`, `"saved"` or `"error"` (and the error).
 * @property {Function} onSettled - called when the queue is empty again.
 */

/**
 * Read the label of an image from the API (and keep it).
 * @param {SessionState} state - the session.
 * @param {string} imageId - the image id.
 * @returns {Promise<LabelInfo>} the label with its current `rev`.
 */
async function loadLabel(state, imageId) {
  const at = state.changes;
  const info = fromApi(await api(`${state.base}/labels/${imageId}`, { quiet: true }));
  if (at === state.changes) {  // a write queued meanwhile knows better: do not give back its old `rev`
    state.known.set(imageId, info);
  }
  return info;
}

/**
 * Run a job after the ones before it, counting it for the "saving" state.
 * @param {SessionState} state - the session.
 * @param {Function} job - an async function that returns an outcome.
 * @returns {Promise<Object>} the outcome of the job.
 */
function enqueueJob(state, job) {
  state.changes += 1;
  state.pending += 1;
  state.onSave("saving");
  const run = state.tail.then(job);
  state.tail = run.then(() => undefined, () => undefined);
  return run.then((outcome) => {
    state.pending -= 1;
    if (outcome.status === "error") {
      state.onSave("error", outcome.error);
    } else if (state.pending === 0) {
      state.onSave("saved");
    }
    if (state.pending === 0) {
      state.onSettled();
    }
    return outcome;
  });
}

/**
 * Set or clear the class of an image with the `rev` known for it.
 * @param {SessionState} state - the session.
 * @param {string} imageId - the image id.
 * @param {string|null} classId - the class, or null to clear.
 * @param {boolean} record - remember it so it can be undone.
 * @param {"human"|"corrected"|"confirmed"} [source] - how the person decided: `confirmed` accepts the suggestion of a
 *   model as it is, `corrected` changes the class it suggested, `human` is a label made without one.
 * @param {"click"|"key"|null} [how] - how the person picked it, kept with the label so a change can be traced.
 * @returns {Promise<Object>} `{status: "ok", label}`, `{status: "conflict", current}` or `{status: "error", error}`.
 */
async function writeLabel(state, imageId, classId, record, source = "human", how = null) {
  const { base, known } = state;
  try {
    const before = known.get(imageId) ?? (await loadLabel(state, imageId));
    let answer;
    if (classId === null) {
      answer = await api(`${base}/labels/${imageId}?rev=${before.rev}${how ? `&via=${how}` : ""}`, { method: "DELETE", quiet: true });
    } else if (source === "confirmed") {
      answer = await api(`${base}/suggestions/${imageId}/accept`, { method: "POST", body: { rev: before.rev }, quiet: true });
    } else {
      answer = await api(`${base}/labels/${imageId}`, { method: "PUT", body: { class_id: classId, rev: before.rev, source, ...(how ? { via: how } : {}) }, quiet: true });
    }
    const label = fromApi(answer);
    known.set(imageId, label);
    if (record && before.classId !== classId) {
      keepChange(state, { imageId, before: before.classId, after: classId, source });
    }
    return { status: "ok", label, before: before.classId };
  } catch (error) {
    if (source !== "human" && error instanceof ApiError && (error.code === "no_suggestion" || error.code === "invalid_request")) {
      return writeLabel(state, imageId, classId, record, "human", how);  // the suggestion is gone: it is a plain label by the person
    }
    return refusedWrite(state, imageId, error);
  }
}

/**
 * Give the classes of a label as a set to compare: null when the image has no label, empty for "none of these".
 * @param {LabelInfo} info - the label.
 * @returns {string[]|null} the classes.
 */
export function setOfLabel(info) {
  return info.classes?.length || info.complete ? [...(info.classes ?? [])] : null;
}

/**
 * Tell whether two sets of classes are the same (null is no label).
 * @param {string[]|null} a - one set.
 * @param {string[]|null} b - the other.
 * @returns {boolean} true when they hold the same classes.
 */
export function sameSet(a, b) {
  if (a === null || b === null) {
    return a === b;
  }
  return a.length === b.length && a.every((id) => b.includes(id));
}

/**
 * Set every class of an image in a project with several classes per image (empty: "none of these"; null clears the
 * label) with the `rev` known for it.
 * @param {SessionState} state - the session.
 * @param {string} imageId - the image id.
 * @param {string[]|null} classes - the classes.
 * @param {boolean} record - remember it so it can be undone.
 * @param {"click"|"key"|null} [how] - how the person picked them.
 * @returns {Promise<Object>} `{status: "ok", label, before}` (`before` is the set it had), `{status: "conflict",
 *   current}` or `{status: "error", error}`.
 */
async function writeSet(state, imageId, classes, record, how = null) {
  const { base, known } = state;
  try {
    const before = known.get(imageId) ?? (await loadLabel(state, imageId));
    const via = how ? { via: how } : {};
    const answer = classes === null
      ? await api(`${base}/labels/${imageId}?rev=${before.rev}${how ? `&via=${how}` : ""}`, { method: "DELETE", quiet: true })
      : await api(`${base}/labels/${imageId}/classes`, { method: "PUT", body: { classes, rev: before.rev, ...via }, quiet: true });
    const label = fromApi(answer);
    known.set(imageId, label);
    const was = setOfLabel(before);
    if (record && !sameSet(was, classes)) {
      keepChange(state, { imageId, setBefore: was, setAfter: classes });
    }
    return { status: "ok", label, before: was };
  } catch (error) {
    return refusedWrite(state, imageId, error);
  }
}

/**
 * Turn a refused write into an outcome.
 * @param {SessionState} state - the session.
 * @param {string} imageId - the image id.
 * @param {Error} error - what the API answered.
 * @returns {Promise<Object>} `{status: "conflict", current}` for an old `rev` (the label that is there now, read again
 *   when the answer does not carry it, so the old `rev` is never sent twice), else `{status: "error", error}`.
 */
async function refusedWrite(state, imageId, error) {
  if (!(error instanceof ApiError && error.status === 409 && (error.params?.current || error.code === "label_conflict"))) {
    return { status: "error", error };
  }
  let current;
  if (error.params?.current) {
    current = fromStored(error.params.current);
    current.rev = error.params.current_rev ?? current.rev;
  } else {
    state.known.delete(imageId);
    try {
      current = await loadLabel(state, imageId);
    } catch (readError) {
      return { status: "error", error: readError };
    }
  }
  state.known.set(imageId, current);
  return { status: "conflict", current };
}

/**
 * Answer the suggestion of an image with the `rev` known for it.
 * @param {SessionState} state - the session.
 * @param {string} imageId - the image id.
 * @param {"accept"|"correct"|"reject"} action - the answer.
 * @param {string|null} classId - the class chosen instead, for `correct`.
 * @param {string|null} run - the run of the suggestion shown: a suggestion a newer version replaced meanwhile is
 *   refused (`suggestion_changed`) and nothing is written.
 * @returns {Promise<Object>} `{status: "ok", label, before}`, `{status: "changed", model}` (a newer version replaced the
 *   suggestion), `{status: "conflict", current}` or `{status: "error", error}`.
 */
async function answerSuggestion(state, imageId, action, classId, run) {
  const { base, known } = state;
  try {
    const before = known.get(imageId) ?? (await loadLabel(state, imageId));
    const op = { id: "s1", action, ...(classId ? { class_id: classId } : {}) };
    const body = { rev: before.rev, ops: [op], ...(run ? { run } : {}) };
    const answer = await api(`${base}/suggestions/${imageId}/review`, { method: "POST", body, quiet: true });
    const label = fromApi(answer);
    known.set(imageId, label);
    keepChange(state, { imageId, before: before.classId, review: true, action, classId });
    return { status: "ok", label, before: before.classId };
  } catch (error) {
    if (error instanceof ApiError && error.code === "suggestion_changed") {
      return { status: "changed", model: error.params?.model ?? null };  // nothing was written: not a failed save
    }
    return refusedWrite(state, imageId, error);
  }
}

/**
 * Take back the answer to a suggestion: the image is pending review again. The answer is named, so it is taken back
 * even when later changes of the image were undone before it (each of them is a write of its own).
 * @param {SessionState} state - the session.
 * @param {string} imageId - the image id.
 * @param {"accept"|"correct"|"reject"} action - the answer to take back.
 * @returns {Promise<Object>} the outcome, as `answerSuggestion`.
 */
async function undoAnswer(state, imageId, action) {
  const { base, known } = state;
  try {
    const before = known.get(imageId) ?? (await loadLabel(state, imageId));
    const body = { rev: before.rev, answer: action };
    const label = fromApi(await api(`${base}/suggestions/${imageId}/undo`, { method: "POST", body, quiet: true }));
    known.set(imageId, label);
    return { status: "ok", label, before: before.classId };
  } catch (error) {
    return refusedWrite(state, imageId, error);
  }
}

/**
 * Forget the rejections of a class on an image, or give them back (`restore`, the Undo of the toast).
 * @param {SessionState} state - the session.
 * @param {string} imageId - the image id.
 * @param {string|null} classId - the class; null for a rejected "None of these".
 * @param {boolean} restore - true to give them back.
 * @returns {Promise<Object>} `{status: "ok", label}`, `{status: "conflict", current}` or `{status: "error", error}`.
 */
async function forgetRejections(state, imageId, classId, restore) {
  const { base, known } = state;
  try {
    const before = known.get(imageId) ?? (await loadLabel(state, imageId));
    const body = { rev: before.rev, class_id: classId, ...(restore ? { restore: true } : {}) };
    const label = fromApi(await api(`${base}/suggestions/${imageId}/forget`, { method: "POST", body, quiet: true }));
    known.set(imageId, label);
    return { status: "ok", label };
  } catch (error) {
    return refusedWrite(state, imageId, error);
  }
}

/**
 * Take back an "Accept as they are": its images are pending review again (those changed since keep their label).
 * @param {SessionState} state - the session.
 * @param {Array<{image_id: string, rev: number}>} written - the images the batch wrote.
 * @returns {Promise<Object>} `{status: "ok", batch, undone, skipped}` or `{status: "error", batch, error}`.
 */
async function undoAccepted(state, written) {
  for (const item of written) {
    state.known.delete(item.image_id);  // their `rev` changes: read again when opened
  }
  try {
    return { status: "ok", batch: written, ...(await undoBatch(state.base, written)) };
  } catch (error) {
    return { status: "error", batch: written, error };
  }
}

/**
 * Take the last change off the undo stack and undo it.
 * @param {SessionState} state - the session.
 * @returns {Promise<Object>} the outcome plus `imageId` and `classId`, or `{status: "nothing"}` when there is nothing to undo.
 */
async function undoLast(state) {
  const last = state.undoStack.pop();
  if (!last) {
    return { status: "nothing" };
  }
  if (last.batch) {
    return undoAccepted(state, last.batch);  // a batch is never redone: a new sample decides again
  }
  if (last.check) {
    return { status: "ok", check: last.check };  // the page takes the check back; a check is never redone
  }
  if (last.setAfter !== undefined) {
    const back = await writeSet(state, last.imageId, last.setBefore, false);
    if (back.status === "ok") {
      state.redoStack.push(last);
    }
    return { ...back, imageId: last.imageId, classes: last.setBefore };
  }
  const outcome = last.review ? await undoAnswer(state, last.imageId, last.action) : await writeLabel(state, last.imageId, last.before, false);
  if (outcome.status === "ok") {
    state.redoStack.push(last);
  }
  return { ...outcome, imageId: last.imageId, classId: last.review ? null : last.before, ...(last.review ? { review: true } : {}) };
}

/**
 * Take the last change an undo took back off the redo stack and make it again (it can be undone again).
 * @param {SessionState} state - the session.
 * @returns {Promise<Object>} the outcome plus `imageId`, `classId` (the class the image has now) and `review` (an
 *   answer to a suggestion), or `{status: "nothing"}` when there is nothing to redo.
 */
async function redoLast(state) {
  const next = state.redoStack.pop();
  if (!next) {
    return { status: "nothing" };
  }
  if (next.setAfter !== undefined) {
    return { ...(await writeSet(state, next.imageId, next.setAfter, true)), imageId: next.imageId, classes: next.setAfter };
  }
  if (next.review) {
    const outcome = await answerSuggestion(state, next.imageId, next.action, next.classId ?? null, null);
    const oneClass = next.action === "reject" && Boolean(next.classId);  // one class of a set: the suggestion stays
    return { ...outcome, imageId: next.imageId, classId: outcome.label?.classId ?? null, review: true, oneClass };
  }
  return { ...(await writeLabel(state, next.imageId, next.after, true, next.source)), imageId: next.imageId, classId: next.after };
}

/**
 * Build the methods of a session that write a label: each one forgets what can be redone.
 * @param {Object} state - the state of the session.
 * @returns {Object} `answer`, `write` and `writeSet`.
 */
function labelWrites(state) {
  return {
    /**
     * Answer the suggestion of an image (accept, correct with another class, or reject).
     * @param {string} imageId - the image id.
     * @param {"accept"|"correct"|"reject"} action - the answer.
     * @param {string|null} [classId] - the class chosen instead, for `correct`.
     * @param {string|null} [run] - the run of the suggestion shown (see `answerSuggestion`).
     * @returns {Promise<Object>} the outcome (see `answerSuggestion`); a new answer forgets what can be redone.
     */
    answer(imageId, action, classId = null, run = null) {
      state.redoStack.length = 0;
      return enqueueJob(state, () => answerSuggestion(state, imageId, action, classId, run));
    },
    /**
     * Set the class of an image, or clear it with `null`.
     * @param {string} imageId - the image id.
     * @param {string|null} classId - the class id, or null to clear the label.
     * @param {"human"|"corrected"|"confirmed"} [source] - the provenance (see `writeLabel`).
     * @param {"click"|"key"|null} [how] - how the person picked it (see `writeLabel`).
     * @returns {Promise<Object>} the outcome (see `writeLabel`); a new label forgets what can be redone.
     */
    write(imageId, classId, source = "human", how = null) {
      state.redoStack.length = 0;
      return enqueueJob(state, () => writeLabel(state, imageId, classId, true, source, how));
    },
    /**
     * Set every class of an image in a project with several classes per image.
     * @param {string} imageId - the image id.
     * @param {string[]|null} classes - the classes (empty: "none of these"; null clears the label).
     * @param {"click"|"key"|null} [how] - how the person picked them.
     * @returns {Promise<Object>} the outcome (see `writeSet`); a new label forgets what can be redone.
     */
    writeSet(imageId, classes, how = null) {
      state.redoStack.length = 0;
      return enqueueJob(state, () => writeSet(state, imageId, classes, true, how));
    },
  };
}

/**
 * Create the session of a project.
 * @param {Object} options - how it works.
 * @param {string} options.projectId - the project.
 * @param {string} [options.type] - the annotation type whose labels are written.
 * @param {Function} options.onSave - called with `"saving"`, `"saved"` or `"error"` (and the error) as writes run.
 * @param {Function} options.onSettled - called when the queue is empty again (the page refreshes its counts).
 * @returns {Object} the session: `load`, `cached`, `changes`, `remember`, `write`, `writeSet`, `keepBatch`, `keepCheck`,
 *   `takeCheck`, `drop`, `undoBatch`, `undo`, `canUndo`, `redo` and `canRedo`.
 */
export function createLabelSession({ projectId, type = CLASSIFICATION, onSave, onSettled }) {
  const state = { base: typePath(projectId, type), known: new Map(), undoStack: [], redoStack: [], tail: Promise.resolve(), pending: 0, changes: 0, onSave, onSettled };
  const { known, undoStack, redoStack } = state;
  return {
    load: (imageId) => loadLabel(state, imageId),
    cached: (imageId) => known.get(imageId),
    /**
     * Count the writes queued so far.
     * @returns {number} the count; a read that began at another count may be out of date.
     */
    changes: () => state.changes,
    /**
     * Wait for the writes queued so far, and those queued while waiting.
     * @returns {Promise<void>} resolves when none is left.
     */
    async settled() {
      let tail;
      do {
        tail = state.tail;
        await tail;
      } while (tail !== state.tail);
    },
    /**
     * Forget the rejections of a class on an image (Info > Rejected), or give them back.
     * @param {string} imageId - the image id.
     * @param {string|null} classId - the class; null for a rejected "None of these".
     * @param {boolean} [restore] - true for the Undo.
     * @returns {Promise<Object>} the outcome (see `forgetRejections`).
     */
    forget: (imageId, classId, restore = false) => enqueueJob(state, () => forgetRejections(state, imageId, classId, restore)),
    ...labelWrites(state),
    /**
     * Keep a label the page learned another way (the list of images, a resolved conflict).
     * @param {string} imageId - the image id.
     * @param {LabelInfo} info - the label.
     */
    remember(imageId, info) {
      known.set(imageId, info);
    },
    /**
     * Undo the last change made here (waits for the writes before it).
     * @returns {Promise<Object|null>} the outcome plus `imageId`, `classId` restored and `review` (an answer to a suggestion
     *   was taken back: the image is pending review again), or null when there is nothing to undo.
     */
    undo() {
      return enqueueJob(state, () => undoLast(state)).then((outcome) => (outcome.status === "nothing" ? null : outcome));
    },
    /**
     * Keep an "Accept as they are" on the undo stack, so Ctrl + Z takes it back.
     * @param {Array<{image_id: string, rev: number}>} written - the images the batch wrote.
     */
    keepBatch(written) {
      redoStack.length = 0;
      keepChange(state, { batch: written });
    },
    keepCheck: (check) => keepCheck(state, check),
    takeCheck: (check) => takeChange(state, (change) => change.check === check),
    /**
     * Forget the labels kept of some images: they changed under the screen and are read again when opened.
     * @param {string[]} imageIds - the images.
     */
    drop(imageIds) {
      for (const imageId of imageIds) {
        known.delete(imageId);
      }
    },
    /**
     * Take back an "Accept as they are" kept on the undo stack (the Undo of its message).
     * @param {Array<{image_id: string, rev: number}>} written - the images of the batch, as given to `keepBatch`.
     * @returns {Promise<Object|null>} the outcome (see `undoAccepted`), or null when it was already undone.
     */
    undoBatch(written) {
      const kept = takeChange(state, (change) => change.batch === written);
      return kept ? enqueueJob(state, () => undoAccepted(state, written)) : Promise.resolve(null);
    },
    canUndo: () => undoStack.length > 0,
    /**
     * Name the image of the change Undo would take back next.
     * @returns {string|null} the image id, or null for nothing or a change of several images (a batch, a check).
     */
    lastImageId: () => undoStack.at(-1)?.imageId ?? null,
    /**
     * Make again the last change an undo took back (waits for the writes before it).
     * @returns {Promise<Object|null>} the outcome (see `redoLast`), or null when there is nothing to redo.
     */
    redo() {
      return enqueueJob(state, () => redoLast(state)).then((outcome) => (outcome.status === "nothing" ? null : outcome));
    },
    canRedo: () => redoStack.length > 0,
  };
}
