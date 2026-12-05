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
 * @module components/box-session
 */

import { ApiError, api } from "../shell/api.js";
import { typePath } from "../shell/types.js";
import { ringBounds } from "./polygon-geometry.js";

const SAVE_DELAY_MS = 300;
const HISTORY_MAX = 100;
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
 * @returns {Object} `{id, kind, class_id, bbox, source}` with `points` and `holes` for a polygon, `area` and `png`
 *   (the stored file) for a mask.
 */
export function shapeItem(item) {
  const common = { id: item.id, kind: item.kind, class_id: item.class_id ?? item.class, source: item.source ?? "human" };
  if (item.kind === "polygon") {
    const points = item.points.map((point) => [...point]);
    return { ...common, points, holes: (item.holes ?? []).map((ring) => ring.map((point) => [...point])), bbox: ringBounds(points) };
  }
  return { ...common, bbox: [...item.bbox], area: item.area ?? null, png: item.png ?? null };
}

/**
 * Write an item of the editor the way `PUT .../shapes` takes it.
 * @param {Object} item - a polygon or a mask of the editor.
 * @returns {Object} the shape to send: the rings of a polygon, nothing more for a mask (its pixels stay).
 */
export function shapeBody(item) {
  const common = { id: item.id, class_id: item.class_id, kind: item.kind, source: item.source };
  return item.kind === "polygon" ? { ...common, points: item.points, holes: item.holes ?? [] } : common;
}

/**
 * Turn the label the API gives into the state of an image.
 * @param {Object} out - the label (`rev`, `objects`, `complete`, `absent`, `rejected`), from a read or a conflict.
 * @param {boolean} [shapes=false] - true in a segmentation type: the list holds its polygons and masks.
 * @returns {{rev: number, boxes: Object[], complete: boolean, absent: string[], rejected: Object[]}} the state;
 *   `rejected` lists the suggested boxes a person rejected (`{class_id, model, at, forgotten_at}`), oldest first.
 */
export function stateFrom(out, shapes = false) {
  const boxes = shapes
    ? (out.objects ?? []).filter((item) => SHAPE_KINDS.has(item.kind)).map(shapeItem)
    : (out.objects ?? [])
      .filter((item) => item.kind === "box")
      .map((item) => ({ id: item.id, class_id: item.class_id ?? item.class, bbox: [...item.bbox], source: item.source ?? "human" }));
  const rejected = (out.rejected ?? [])
    .filter((row) => Array.isArray(row.bbox))
    .map((row) => ({ class_id: row.class_id, model: row.model ?? null, at: row.at ?? null, forgotten_at: row.forgotten_at ?? null }));
  return { rev: out.rev ?? 0, boxes, complete: Boolean(out.complete), absent: [...(out.absent ?? [])], rejected };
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
 * Create the session.
 * @param {Object} options - how it works.
 * @param {string} options.projectId - the project.
 * @param {string} options.type - the annotation type (one whose label is a set of boxes, or of shapes).
 * @param {boolean} [options.shapes=false] - true in a segmentation type: polygons and masks, saved with `.../shapes`.
 * @param {Function} options.onSave - called with `"saving"`, `"saved"` or `"error"` (and the error).
 * @param {Function} options.onSaved - called with `(imageId, state)` after a write the server accepted.
 * @param {Function} options.onConflict - called with `(imageId, theirs, mine)` when another tab changed the image.
 * @param {Function} [options.maskPng] - gives the PNG (base64) a save sends for a mask, `(imageId, mask, before)`,
 *   or null when its stored pixels stay (the brush, issue #226).
 * @param {number} [options.delay] - how long after the last change the save starts, ms.
 * @returns {Object} the session: `load`, `state`, `seen`, `change`, `adopt`, `undo`, `redo`, `canUndo`, `canRedo`,
 *   `keepMine`, `keepTheirs`, `flush` and `pending`.
 */
export function createBoxSession({ projectId, type, shapes = false, onSave, onSaved, onConflict, maskPng = null, delay = SAVE_DELAY_MS }) {
  const base = typePath(projectId, type);
  const read = (out) => stateFrom(out, shapes);
  /** @type {Map<string, {saved: Object, current: Object, past: Object[], future: Object[], seen: Set<string>, timer: number|null, writing: Promise|null}>} */
  const images = new Map();

  /**
   * Give the record of an image (created empty on first use).
   * @param {string} imageId - the image.
   * @param {Object} state - its state as read.
   * @returns {Object} the record.
   */
  function record(imageId, state) {
    let found = images.get(imageId);
    if (!found) {
      found = { saved: state, current: state, past: [], future: [], seen: new Set(state.boxes.map((box) => box.id)), timer: null, writing: null };
      images.set(imageId, found);
    }
    return found;
  }

  /**
   * Build the body of a save: the boxes, or the shapes with the PNG of each mask whose pixels changed.
   * @param {string} imageId - the image.
   * @param {Object} sending - the state to save.
   * @param {Object} saved - the state of the last save.
   * @returns {Promise<Object>} the body of the PUT.
   */
  async function bodyOf(imageId, sending, saved) {
    const marks = { rev: saved.rev, complete: sending.complete, absent: sending.absent };
    if (!shapes) {
      return { ...marks, boxes: sending.boxes.map((box) => ({ id: box.id, class_id: box.class_id, bbox: box.bbox, source: box.source })) };
    }
    const before = new Map(saved.boxes.map((box) => [box.id, box]));
    const bodies = await Promise.all(sending.boxes.map(async (box) => {
      const body = shapeBody(box);
      const png = box.kind === "mask" && maskPng ? await maskPng(imageId, box, before.get(box.id) ?? null) : null;
      return png ? { ...body, png } : body;
    }));
    return { ...marks, shapes: bodies };
  }

  /**
   * Write the state of an image now (one write at a time per image; a newer state goes in the next one).
   * @param {string} imageId - the image.
   * @returns {Promise<void>} resolves when the image is saved or failed.
   */
  async function write(imageId) {
    const item = images.get(imageId);
    window.clearTimeout(item.timer);
    item.timer = null;
    if (item.writing) {
      await item.writing;
    }
    if (sameState(item.current, item.saved)) {
      onSave("saved");
      return;
    }
    const sending = item.current;
    onSave("saving");
    item.writing = bodyOf(imageId, sending, item.saved)
      .then((body) => api(`${base}/labels/${imageId}/${shapes ? "shapes" : "boxes"}`, { method: "PUT", body, quiet: true }))
      .then(
      (out) => {
        const saved = read(out);
        const untouched = item.current === sending;  // nothing changed while the write was on its way
        item.saved = { ...sending, rev: saved.rev };
        item.current = untouched ? item.saved : { ...item.current, rev: saved.rev };
        item.writing = null;
        onSaved(imageId, saved);
        if (untouched) {
          onSave("saved");
        } else {
          schedule(imageId);
        }
      },
      (error) => {
        item.writing = null;
        if (error instanceof ApiError && error.code === "label_conflict") {
          onSave("saved");
          onConflict(imageId, read(error.params.current ?? {}), sending);
          return;
        }
        onSave("error", error);
      },
    );
    await item.writing;
  }

  /**
   * Save an image a moment after its last change.
   * @param {string} imageId - the image.
   */
  function schedule(imageId) {
    const item = images.get(imageId);
    window.clearTimeout(item.timer);
    item.timer = window.setTimeout(() => write(imageId), delay);
  }

  /**
   * Put a new state on screen and in the history, and save it.
   * @param {string} imageId - the image.
   * @param {Object} next - the new boxes and marks.
   * @param {boolean} [keepFuture=false] - true for a redo (the redo list stays).
   */
  function move(imageId, next, keepFuture = false) {
    const item = images.get(imageId);
    item.current = { ...rounded(next), rev: item.current.rev };
    for (const box of next.boxes) {
      item.seen.add(box.id);
    }
    if (!keepFuture) {
      item.future = [];
    }
    schedule(imageId);
  }

  return {
    /**
     * Read the boxes of an image (once; later calls give what is in memory).
     * @param {string} imageId - the image.
     * @returns {Promise<Object>} its state on screen.
     */
    async load(imageId) {
      if (!images.has(imageId)) {
        const out = await api(`${base}/labels/${imageId}`, { quiet: true });
        record(imageId, read(out));
      }
      return images.get(imageId).current;
    },
    state: (imageId) => images.get(imageId)?.current ?? null,
    seen: (imageId) => images.get(imageId)?.seen ?? new Set(),
    /**
     * Change the state of an image (a box drawn, moved, deleted, a mark set) and save it.
     * @param {string} imageId - the image (already loaded).
     * @param {{boxes: Object[], complete: boolean, absent: string[]}} next - the new state.
     */
    change(imageId, next) {
      const item = images.get(imageId);
      if (!item || sameState(item.current, next)) {
        return;
      }
      item.past.push(item.current);
      if (item.past.length > HISTORY_MAX) {
        item.past.shift();
      }
      move(imageId, next);
    },
    /**
     * Take a label the server wrote for another reason (the answer to a suggestion) as the state of an image. The
     * history of the image starts again from it, since the server has its own undo for that write.
     * @param {string} imageId - the image (already loaded).
     * @param {Object} out - the label the API gave.
     * @returns {Object} the state now.
     */
    adopt(imageId, out) {
      const item = images.get(imageId) ?? record(imageId, read(out));
      const state = read(out);
      window.clearTimeout(item.timer);
      item.timer = null;
      item.saved = state;
      item.current = state;
      item.past = [];
      item.future = [];
      for (const box of state.boxes) {
        item.seen.add(box.id);
      }
      return state;
    },
    /**
     * Go back one change on an image.
     * @param {string} imageId - the image.
     * @returns {Object|null} the state now, or null when there was nothing to undo.
     */
    undo(imageId) {
      const item = images.get(imageId);
      if (!item || item.past.length === 0) {
        return null;
      }
      item.future.push(item.current);
      move(imageId, item.past.pop(), true);
      return item.current;
    },
    /**
     * Do again the change undone last on an image.
     * @param {string} imageId - the image.
     * @returns {Object|null} the state now, or null when there was nothing to redo.
     */
    redo(imageId) {
      const item = images.get(imageId);
      if (!item || item.future.length === 0) {
        return null;
      }
      item.past.push(item.current);
      move(imageId, item.future.pop(), true);
      return item.current;
    },
    canUndo: (imageId) => (images.get(imageId)?.past.length ?? 0) > 0,
    canRedo: (imageId) => (images.get(imageId)?.future.length ?? 0) > 0,
    /**
     * After a conflict: save this tab's state over the one of the other tab.
     * @param {string} imageId - the image.
     * @param {Object} theirs - the state the server has (its `rev` is the one to send).
     * @param {Object} mine - the state of this tab.
     */
    keepMine(imageId, theirs, mine) {
      const item = images.get(imageId);
      item.saved = theirs;
      item.current = { ...mine, rev: theirs.rev };
      schedule(imageId);
    },
    /**
     * After a conflict: take the state of the other tab and forget this tab's history of the image.
     * @param {string} imageId - the image.
     * @param {Object} theirs - the state the server has.
     */
    keepTheirs(imageId, theirs) {
      const item = images.get(imageId);
      item.saved = theirs;
      item.current = theirs;
      item.past = [];
      item.future = [];
      for (const box of theirs.boxes) {
        item.seen.add(box.id);
      }
    },
    /**
     * Save every image that has a change waiting (the page is left or another image opens).
     * @returns {Promise<void>} resolves when the writes ended.
     */
    async flush() {
      await Promise.all([...images.keys()].filter((id) => images.get(id).timer !== null).map((id) => write(id)));
    },
    pending: () => [...images.values()].some((item) => item.timer !== null || item.writing !== null),
  };
}
