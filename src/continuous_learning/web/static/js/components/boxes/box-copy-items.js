/**
 * The objects a copy of the previous image places on the image on screen (`box-copy.js`): each one is a fresh object of
 * the person (`source: "human"`, whoever drew the original), without its id (the copy gives the ids). A box and a
 * polygon are copied from the state of the source image; a mask is read from its stored PNG onto the grid of the
 * image on screen, so its pixels are saved with the copy. A box keeps its track: on another frame of a video it is the
 * same object.
 * @module components/boxes/box-copy-items
 */

import { withTrack } from "../object-tracks.js";
import { maskUrl } from "./box-data.js";

/**
 * Copy the rings of a polygon.
 * @param {number[][][]} rings - the rings (lists of `[x, y]`).
 * @returns {number[][][]} the same rings, not shared with the source.
 */
function cloneRings(rings) {
  return rings.map((ring) => ring.map((point) => [...point]));
}

/**
 * Make the copy of one object that is a box or a polygon.
 * @param {Object} item - the object of the source image.
 * @returns {Object} the same object as the person's, without an id.
 */
function cloneItem(item) {
  if (item.kind === "polygon") {
    return { kind: "polygon", class_id: item.class_id, points: item.points.map((point) => [...point]), holes: cloneRings(item.holes ?? []), bbox: [...item.bbox], source: "human" };
  }
  return withTrack({ class_id: item.class_id, bbox: [...item.bbox], source: "human" }, item.track ?? null);  // the same object on another frame
}

/**
 * Make the copy of the objects of a source image, in their order.
 * @param {Object} s - the state of the screen (`createState`).
 * @param {{id: string}} source - the image the objects come from.
 * @param {Object[]} items - the objects to copy (of the state of the source image).
 * @returns {Promise<Object[]>} the copies, without ids; a mask whose PNG cannot be read is left out.
 */
export async function copiedItems(s, source, items) {
  const made = await Promise.all(items.map(async (item) => {
    if (item.kind !== "mask") {
      return cloneItem(item);
    }
    const pixels = await s.editor.readMask(maskUrl(s, source.id, item.id));
    return pixels ? { kind: "mask", class_id: item.class_id, source: "human", ...pixels } : null;
  }));
  return made.filter((item) => item !== null);
}
