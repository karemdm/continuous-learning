/**
 * The writes of the box editor: reading the boxes of an image, keeping its undo and redo history, and saving the
 * whole state of the image (`PUT .../labels/{image}/boxes`) a moment after the last change. The polygon editor of
 * the segmentation types uses the same session with `shapes`: its list holds polygons and masks and is saved with
 * `PUT .../labels/{image}/shapes` (a mask painted with the brush sends its PNG; an untouched one keeps its pixels).
 *
 * One image is one state `{rev, boxes, complete, absent}`. A change is drawn at once and saved in the background;
 * quick changes are merged into one write, and a write never overlaps the previous one of the same image, so the
 * `rev` it sends is always the last one the server gave. When another tab changed the image first the server
 * answers 409 with what is there now and `onConflict` lets the page ask which one to keep. Undo and redo are new
 * saves of an earlier state, so they follow the same rules.
 * @module components/boxes/box-session
 */

import { ApiError, api } from "../../shell/api.js";
import { typePath } from "../../shell/types.js";
import { flagBody, flagsRead } from "../object-flags.js";
import { trackBody, trackRead } from "../object-tracks.js";
import { ringBounds } from "../shapes/polygon-geometry.js";
import { mergeStates, renamedIds } from "./box-merge.js";

const SAVE_DELAY_MS = 300;
const HISTORY_MAX = 100;
/** Presses of the arrow keys closer than this (ms) on the same objects are one undo step. */
const RUN_MS = 1500;
const DIGITS = 1e6;  // the server rounds coordinates to 1e-6: the screen keeps the same values

/** The kinds of shape of a segmentation type. */
const SHAPE_KINDS = new Set(["polygon", "mask"]);

/**
 * Round a coordinate the way the server stores it.
 * @param {number} value - the coordinate, relative.
 * @returns {number} the value rounded to 1e-6.
 */
function roundOne(value) {
  return Math.round(value * DIGITS) / DIGITS;
}

/**
 * Round the vertices of a ring.
 * @param {number[][]} ring - the vertices.
 * @returns {number[][]} the vertices rounded to 1e-6.
 */
function roundRing(ring) {
  return ring.map((point) => point.map(roundOne));
}

/**
 * Round the coordinates of one item of a state: the box of a box or a mask, the rings of a polygon.
 * @param {Object} item - a box, a polygon or a mask.
 * @returns {Object} the same item rounded to 1e-6 (the box of a polygon follows its rounded vertices).
 */
function roundItem(item) {
  if (item.kind !== "polygon") {
    return { ...item, bbox: item.bbox.map(roundOne) };
  }
  const points = roundRing(item.points);
  return { ...item, points, holes: (item.holes ?? []).map(roundRing), bbox: ringBounds(points) };
}

/**
 * Round the coordinates of the boxes of a state the way the server stores them.
 * @param {{boxes: Object[]}} state - a state.
 * @returns {Object} the same state with each `bbox` (and the vertices of each polygon) rounded to 1e-6.
 */
export function rounded(state) {
  return { ...state, boxes: state.boxes.map(roundItem) };
}

/**
 * Turn a stored polygon or mask into an item of the editor.
 * @param {Object} item - the object as the API gives it (`kind`, `class`, `points` and `holes`, or `bbox` and `area`).
 * @returns {Object} `{id, kind, class_id, bbox, source}` (with `track` and `interpolated` when it has them) with `points` and `holes` for a polygon, `area` and `png`
 *   (the stored file) for a mask.
 */
function shapeItem(item) {
  const common = { id: item.id, kind: item.kind, class_id: item.class_id ?? item.class, source: item.source ?? "human", ...flagsRead(item), ...trackRead(item) };
  if (item.kind === "polygon") {
    const points = item.points.map((point) => [...point]);
    return { ...common, points, holes: (item.holes ?? []).map((ring) => ring.map((point) => [...point])), bbox: ringBounds(points) };
  }
  return { ...common, bbox: [...item.bbox], area: item.area ?? null, png: item.png ?? null };
}

/**
 * Write an item of the editor the way `PUT .../shapes` takes it.
 * @param {Object} item - a polygon or a mask of the editor.
 * @returns {Object} the shape to send, with its track and its mark: the rings of a polygon, nothing more for a mask
 *   (its pixels stay).
 */
export function shapeBody(item) {
  const common = { id: item.id, class_id: item.class_id, kind: item.kind, source: item.source, ...trackBody(item) };
  return item.kind === "polygon" ? { ...common, ...flagBody(item), points: item.points, holes: item.holes ?? [] } : common;
}

/**
 * Turn the label the API gives into the state of an image.
 * @param {Object} out - the label (`rev`, `objects`, `complete`, `absent`, `status`, `rejected`), from a read or a
 *   conflict.
 * @param {boolean} [shapes=false] - true in a segmentation type: the list holds its polygons and masks.
 * @returns {{rev: number, boxes: Object[], complete: boolean, absent: string[], status: ?string, rejected: Object[]}}
 *   the state; `status` is the state of the image as the server last saved it (`to_label`, `in_progress`,
 *   `complete` or `no_object`), and `rejected` lists the suggested boxes a person rejected
 *   (`{class_id, model, at, forgotten_at}`), oldest first.
 */
export function stateFrom(out, shapes = false) {
  const boxes = shapes
    ? (out.objects ?? []).filter((item) => SHAPE_KINDS.has(item.kind)).map(shapeItem)
    : (out.objects ?? [])
      .filter((item) => item.kind === "box")
      .map((item) => ({ id: item.id, class_id: item.class_id ?? item.class, bbox: [...item.bbox], source: item.source ?? "human", ...flagsRead(item), ...trackRead(item) }));
  const rejected = (out.rejected ?? [])
    .filter((row) => Array.isArray(row.bbox))
    .map((row) => ({ class_id: row.class_id, model: row.model ?? null, at: row.at ?? null, forgotten_at: row.forgotten_at ?? null }));
  return { rev: out.rev ?? 0, boxes, complete: Boolean(out.complete), absent: [...(out.absent ?? [])], status: out.status ?? null, rejected };
}

/**
 * Tell whether two states hold the same boxes and marks (the `rev` is not compared).
 * @param {Object} a - a state.
 * @param {Object} b - another state.
 * @returns {boolean} true when nothing differs.
 */
export function sameState(a, b) {
  return JSON.stringify([a.boxes, a.complete, a.absent]) === JSON.stringify([b.boxes, b.complete, b.absent]);
}

/**
 * Read a label the API gave as a state of the session.
 * @param {Object} s - the state of the session.
 * @param {Object} out - the label the API gave.
 * @returns {Object} the state.
 */
function read(s, out) {
  return stateFrom(out, s.shapes);
}

/**
 * Give the record of an image (created empty on first use).
 * @param {Object} s - the state of the session.
 * @param {string} imageId - the image.
 * @param {Object} state - its state as read.
 * @returns {Object} the record.
 */
function record(s, imageId, state) {
  let found = s.images.get(imageId);
  if (!found) {
    found = { saved: state, current: state, past: [], future: [], seen: new Set(state.boxes.map((box) => box.id)), timer: null, writing: null, failed: false, held: false, run: null, runAt: 0 };
    s.images.set(imageId, found);
  }
  return found;
}

/**
 * Build the body of one shape of a save, with the PNG of a mask whose pixels changed.
 * @param {Object} s - the state of the session.
 * @param {string} imageId - the image.
 * @param {Object} box - the shape.
 * @param {Map<string, Object>} before - the shapes of the last save, by id.
 * @returns {Promise<Object>} the body of the shape.
 */
async function shapeOf(s, imageId, box, before) {
  const body = shapeBody(box);
  const png = box.kind === "mask" && s.maskPng ? await s.maskPng(imageId, box, before.get(box.id) ?? null) : null;
  return png ? { ...body, png } : body;
}

/**
 * Build the body of a save: the boxes, or the shapes with the PNG of each mask whose pixels changed.
 * @param {Object} s - the state of the session.
 * @param {string} imageId - the image.
 * @param {Object} sending - the state to save.
 * @param {Object} saved - the state of the last save.
 * @returns {Promise<Object>} the body of the PUT.
 */
async function bodyOf(s, imageId, sending, saved) {
  const marks = { rev: saved.rev, complete: sending.complete, absent: sending.absent };
  if (!s.shapes) {
    return { ...marks, boxes: sending.boxes.map((box) => ({ id: box.id, class_id: box.class_id, bbox: box.bbox, source: box.source, ...flagBody(box), ...trackBody(box) })) };
  }
  const before = new Map(saved.boxes.map((box) => [box.id, box]));
  const bodies = await Promise.all(sending.boxes.map((box) => shapeOf(s, imageId, box, before)));
  return { ...marks, shapes: bodies };
}

/**
 * Keep what the server accepted, and save again when the image changed while the write was on its way.
 * @param {Object} s - the state of the session.
 * @param {string} imageId - the image.
 * @param {Object} sending - the state that was sent.
 * @param {Object} out - the answer of the server.
 */
function written(s, imageId, sending, out) {
  const item = s.images.get(imageId);
  const saved = read(s, out);
  const untouched = item.current === sending;  // nothing changed while the write was on its way
  item.saved = { ...sending, rev: saved.rev, status: saved.status };
  item.current = untouched ? item.saved : { ...item.current, rev: saved.rev, status: saved.status };
  item.writing = null;
  s.onSaved(imageId, saved);
  if (untouched) {
    s.onSave("saved");
  } else {
    schedule(s, imageId);
  }
}

/**
 * Tell a failed write: a conflict with another tab, an image that is gone, or an error.
 * @param {Object} s - the state of the session.
 * @param {string} imageId - the image.
 * @param {Object} sending - the state that was sent.
 * @param {Error} error - why it failed.
 */
async function notWritten(s, imageId, sending, error) {
  const item = s.images.get(imageId);
  item.writing = null;
  if (error instanceof ApiError && error.code === "label_conflict") {
    const theirs = error.params?.current ?? (await latest(s, imageId));  // without it a retry would send the old `rev` again
    if (theirs) {
      s.onSave("pending");  // nothing was written: the indicator says "saved" only once the conflict is settled
      s.onConflict(imageId, read(s, theirs), sending, item.saved);
      return;
    }
  }
  if (error instanceof ApiError && error.code === "image_not_found") {
    s.images.delete(imageId);  // the image left the project (the trash, another tab): nothing of it can be written
    s.onSave("saved");
    s.onGone(imageId, error);
    return;
  }
  item.failed = true;  // Try again saves it, though no change is waiting
  s.onSave("error", error);
}

/**
 * Read the label of an image as the server has it now.
 * @param {Object} s - the state of the session.
 * @param {string} imageId - the image.
 * @returns {Promise<Object|null>} the label, or null when it cannot be read.
 */
async function latest(s, imageId) {
  try {
    return await api(`${s.base}/labels/${imageId}`, { quiet: true });
  } catch {
    return null;
  }
}

/**
 * Write the state of an image now (one write at a time per image; a newer state goes in the next one).
 * @param {Object} s - the state of the session.
 * @param {string} imageId - the image.
 * @returns {Promise<void>} resolves when the image is saved or failed.
 */
async function write(s, imageId) {
  const item = s.images.get(imageId);
  window.clearTimeout(item.timer);
  item.timer = null;
  item.failed = false;
  if (item.writing) {
    await item.writing;
  }
  if (item.held) {
    return;  // a copy that waits for the person is never written (see `stage`)
  }
  if (sameState(item.current, item.saved)) {
    s.onSave("saved");
    return;
  }
  const sending = item.current;
  s.onSave("saving");
  item.writing = bodyOf(s, imageId, sending, item.saved)
    .then((body) => api(`${s.base}/labels/${imageId}/${s.shapes ? "shapes" : "boxes"}`, { method: "PUT", body, quiet: true }))
    .then((out) => written(s, imageId, sending, out), (error) => notWritten(s, imageId, sending, error));
  await item.writing;
}

/**
 * Save an image a moment after its last change.
 * @param {Object} s - the state of the session.
 * @param {string} imageId - the image.
 */
function schedule(s, imageId) {
  const item = s.images.get(imageId);
  window.clearTimeout(item.timer);
  item.timer = window.setTimeout(() => write(s, imageId), s.delay);
}

/**
 * Put a new state on screen and in the history, and save it.
 * @param {Object} s - the state of the session.
 * @param {string} imageId - the image.
 * @param {Object} next - the new boxes and marks.
 * @param {boolean} [keepFuture=false] - true for a redo (the redo list stays).
 */
function move(s, imageId, next, keepFuture = false) {
  const item = s.images.get(imageId);
  item.current = { ...rounded(next), rev: item.current.rev };
  item.held = false;
  for (const box of next.boxes) {
    item.seen.add(box.id);
  }
  if (!keepFuture) {
    item.future = [];
  }
  schedule(s, imageId);
}

/**
 * Read the boxes of an image (once; later calls give what is in memory).
 * @param {Object} s - the state of the session.
 * @param {string} imageId - the image.
 * @returns {Promise<Object>} its state on screen.
 */
async function load(s, imageId) {
  if (!s.images.has(imageId)) {
    const out = await api(`${s.base}/labels/${imageId}`, { quiet: true });
    record(s, imageId, read(s, out));
  }
  return s.images.get(imageId).current;
}

/**
 * Tell whether a change continues the run of arrow-key presses that came just before it.
 * @param {Object} item - the image in the session.
 * @param {string|null} run - what the change moves (`move:b1,b2`), or null when it is not an arrow-key press.
 * @returns {boolean} true when it joins the last undo step.
 */
function joinsRun(item, run) {
  const now = Date.now();
  const joins = run !== null && item.run === run && item.past.length > 0 && now - item.runAt < RUN_MS;
  item.run = run;
  item.runAt = now;
  return joins;
}

/**
 * Change the state of an image (a box drawn, moved, deleted, a mark set) and save it.
 * @param {Object} s - the state of the session.
 * @param {string} imageId - the image (already loaded).
 * @param {{boxes: Object[], complete: boolean, absent: string[]}} next - the new state.
 * @param {string|null} [run] - for a press of the arrow keys, what it moves: presses in a row on the same objects
 *   are one undo step (50 nudges of 1 px, or 5 of 10 px, undo at once).
 */
function change(s, imageId, next, run = null) {
  const item = s.images.get(imageId);
  if (!item || sameState(item.current, next)) {
    return;
  }
  if (!joinsRun(item, run)) {
    item.past.push(item.current);
    if (item.past.length > HISTORY_MAX) {
      item.past.shift();
    }
  }
  move(s, imageId, next);
}

/**
 * Put a state on screen and in the history as one step, without saving it: the objects copied from the previous
 * image wait until the person edits them or keeps them (`keep`); one Undo (`discard`) takes the whole copy back.
 * @param {Object} s - the state of the session.
 * @param {string} imageId - the image (already loaded).
 * @param {Object} next - the new boxes and marks.
 * @returns {boolean} true when the state was staged (false when it equals the one on screen).
 */
function stage(s, imageId, next) {
  const item = s.images.get(imageId);
  if (!item || sameState(item.current, next)) {
    return false;
  }
  item.past.push(item.current);
  if (item.past.length > HISTORY_MAX) {
    item.past.shift();
  }
  item.current = { ...rounded(next), rev: item.current.rev };
  for (const box of next.boxes) {
    item.seen.add(box.id);
  }
  item.future = [];
  item.held = true;
  return true;
}

/**
 * Let a staged state be saved (the person confirmed it).
 * @param {Object} s - the state of the session.
 * @param {string} imageId - the image.
 * @returns {boolean} true when a staged state was waiting.
 */
function keep(s, imageId) {
  const item = s.images.get(imageId);
  if (!item?.held) {
    return false;
  }
  item.held = false;
  schedule(s, imageId);
  return true;
}

/**
 * Take back a staged state: the image goes back to what it was before, and nothing was written.
 * @param {Object} s - the state of the session.
 * @param {string} imageId - the image.
 * @returns {Object|null} the state now, or null when nothing was staged.
 */
function discard(s, imageId) {
  const item = s.images.get(imageId);
  if (!item?.held) {
    return null;
  }
  item.current = item.past.pop();
  item.held = false;
  if (!sameState(item.current, item.saved)) {
    schedule(s, imageId);  // a change made before the copy may still wait for its write
  }
  return item.current;
}

/**
 * Start the history of an image again from a state the server has.
 * @param {Object} item - the record of the image.
 * @param {Object} state - the state.
 */
function restart(item, state) {
  item.saved = state;
  item.current = state;
  item.held = false;
  item.past = [];
  item.future = [];
  for (const box of state.boxes) {
    item.seen.add(box.id);
  }
}

/**
 * Take a label the server wrote for another reason (the answer to a suggestion) as the state of an image. The
 * history of the image starts again from it, since the server has its own undo for that write; a label that holds
 * what the image already shows (a track filled or followed on the other frames) only brings its `rev`, and the
 * history stays.
 * @param {Object} s - the state of the session.
 * @param {string} imageId - the image (already loaded).
 * @param {Object} out - the label the API gave.
 * @returns {Object} the state now.
 */
function adopt(s, imageId, out) {
  const item = s.images.get(imageId) ?? record(s, imageId, read(s, out));
  const state = read(s, out);
  if (item.timer === null && item.writing === null && sameState(item.current, state)) {
    item.saved = state;
    item.current = { ...item.current, rev: state.rev, status: state.status };
    return item.current;
  }
  window.clearTimeout(item.timer);
  item.timer = null;
  restart(item, state);
  return state;
}

/**
 * Go back one change on an image.
 * @param {Object} s - the state of the session.
 * @param {string} imageId - the image.
 * @returns {Object|null} the state now, or null when there was nothing to undo.
 */
function undo(s, imageId) {
  const item = s.images.get(imageId);
  if (!item || item.past.length === 0) {
    return null;
  }
  item.run = null;
  item.future.push(item.current);
  move(s, imageId, item.past.pop(), true);
  return item.current;
}

/**
 * Do again the change undone last on an image.
 * @param {Object} s - the state of the session.
 * @param {string} imageId - the image.
 * @returns {Object|null} the state now, or null when there was nothing to redo.
 */
function redo(s, imageId) {
  const item = s.images.get(imageId);
  if (!item || item.future.length === 0) {
    return null;
  }
  item.run = null;
  item.past.push(item.current);
  move(s, imageId, item.future.pop(), true);
  return item.current;
}

/**
 * After a conflict: save this tab's state over the one of the other tab.
 * @param {Object} s - the state of the session.
 * @param {string} imageId - the image.
 * @param {Object} theirs - the state the server has (its `rev` is the one to send).
 * @param {Object} mine - the state of this tab.
 */
function keepMine(s, imageId, theirs, mine) {
  const item = s.images.get(imageId);
  item.saved = theirs;
  item.current = { ...mine, rev: theirs.rev };
  schedule(s, imageId);
}

/**
 * After a conflict: save both changes, this tab's on top of the other tab's. The undo and redo history of the image
 * gets the other tab's change too, so an undo takes back only what this tab did; a box both tabs added under one id
 * keeps the same new id in the whole history (`renamedIds`).
 * @param {Object} s - the state of the session.
 * @param {string} imageId - the image.
 * @param {Object} theirs - the state the server has.
 * @param {Object} mine - the state of this tab.
 * @param {Object} base - the state this tab saved last.
 */
function keepBoth(s, imageId, theirs, mine, base) {
  const item = s.images.get(imageId);
  const renamed = renamedIds(base, [...item.past, mine, ...item.future], theirs, item.seen);
  for (const id of [...theirs.boxes.map((box) => box.id), ...renamed.values()]) {
    item.seen.add(id);
  }
  item.past = item.past.map((state) => mergeStates(base, state, theirs, renamed));
  item.future = item.future.map((state) => mergeStates(base, state, theirs, renamed));
  keepMine(s, imageId, theirs, mergeStates(base, mine, theirs, renamed));
}

/**
 * After a conflict: drop this tab's state for the one of the other tab, which is what the server has.
 * @param {Object} s - the state of the session.
 * @param {string} imageId - the image.
 * @param {Object} theirs - the state the server has.
 */
function keepTheirs(s, imageId, theirs) {
  restart(s.images.get(imageId), theirs);
  s.onSave("saved");
}

/**
 * Forget what the session holds of the other images, after the server changed labels for another reason (a track
 * filled between its keyframes), so the next visit reads them again. An image with a write on its way or waiting is
 * kept, and so is the one on screen.
 * @param {Object} s - the state of the session.
 * @param {string|null} keepId - the image on screen.
 */
function forget(s, keepId) {
  for (const [imageId, item] of [...s.images]) {
    if (imageId !== keepId && item.timer === null && item.writing === null && item.held !== true) {
      s.images.delete(imageId);
    }
  }
}

/**
 * Save every image that has a change waiting (the page is left or another image opens).
 * @param {Object} s - the state of the session.
 * @returns {Promise<void>} resolves when the writes ended.
 */
async function flush(s) {
  await Promise.all([...s.images.keys()].filter((id) => s.images.get(id).timer !== null || s.images.get(id).failed).map((id) => write(s, id)));
}

/**
 * Create the session.
 * @param {Object} options - how it works.
 * @param {string} options.projectId - the project.
 * @param {string} options.type - the annotation type (one whose label is a set of boxes, or of shapes).
 * @param {boolean} [options.shapes=false] - true in a segmentation type: polygons and masks, saved with `.../shapes`.
 * @param {Function} options.onSave - called with `"saving"`, `"saved"`, `"pending"` (a conflict waits for an answer) or `"error"` (and the error).
 * @param {Function} options.onSaved - called with `(imageId, state)` after a write the server accepted.
 * @param {Function} options.onConflict - called with `(imageId, theirs, mine, base)` when another tab changed the image
 *   (`base` is the state this tab saved last).
 * @param {Function} [options.onGone] - called with `(imageId, error)` when a write finds the image gone from the project
 *   (the session forgets it).
 * @param {Function} [options.maskPng] - gives the PNG (base64) a save sends for a mask, `(imageId, mask, before)`,
 *   or null when its stored pixels stay (the brush).
 * @param {number} [options.delay] - how long after the last change the save starts, ms.
 * @returns {Object} the session: `load`, `state`, `seen`, `change`, `stage`, `keep`, `discard`, `isStaged`
 *   (a staged state is on screen and in the history but never written until `keep` or a `change`), `adopt`, `undo`, `redo`, `canUndo`, `canRedo`,
 *   `keepMine`, `keepBoth`, `keepTheirs`, `latest` (the label as the server has it now, or null), `forget` (drops the other images, to read them again), `flush`, `settle` (saves one image now and resolves when the server has it) and
 *   `pending`.
 */
export function createBoxSession({ projectId, type, shapes = false, onSave, onSaved, onConflict, onGone = () => undefined, maskPng = null, delay = SAVE_DELAY_MS }) {
  /** @type {{images: Map<string, {saved: Object, current: Object, past: Object[], future: Object[], seen: Set<string>, timer: number|null, writing: Promise|null, failed: boolean}>}} */
  const s = { base: typePath(projectId, type), shapes, onSave, onSaved, onConflict, onGone, maskPng, delay, images: new Map() };
  return {
    load: (imageId) => load(s, imageId),
    state: (imageId) => s.images.get(imageId)?.current ?? null,
    seen: (imageId) => s.images.get(imageId)?.seen ?? new Set(),
    change: (imageId, next, run = null) => change(s, imageId, next, run),
    stage: (imageId, next) => stage(s, imageId, next),
    keep: (imageId) => keep(s, imageId),
    discard: (imageId) => discard(s, imageId),
    isStaged: (imageId) => s.images.get(imageId)?.held === true,
    adopt: (imageId, out) => adopt(s, imageId, out),
    undo: (imageId) => undo(s, imageId),
    redo: (imageId) => redo(s, imageId),
    canUndo: (imageId) => (s.images.get(imageId)?.past.length ?? 0) > 0,
    canRedo: (imageId) => (s.images.get(imageId)?.future.length ?? 0) > 0,
    keepMine: (imageId, theirs, mine) => keepMine(s, imageId, theirs, mine),
    keepBoth: (imageId, theirs, mine, base) => keepBoth(s, imageId, theirs, mine, base),
    keepTheirs: (imageId, theirs) => keepTheirs(s, imageId, theirs),
    latest: (imageId) => latest(s, imageId),
    forget: (keepId) => forget(s, keepId),
    flush: () => flush(s),
    settle: (imageId) => (s.images.has(imageId) ? (keep(s, imageId), write(s, imageId)) : Promise.resolve()),
    pending: () => [...s.images.values()].some((item) => item.timer !== null || item.writing !== null),
  };
}
