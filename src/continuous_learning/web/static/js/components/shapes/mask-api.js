/**
 * The methods of the polygon editor for masks: the brush, click-to-segment, Merge and Split, the PNG a save sends and the pixels
 * of a stored mask of another image (the copy of the previous image reads them).
 * @module components/shapes/mask-api
 */

import { mergeSelected, splitSelected } from "./mask-actions.js";
import { bitsExtent, maskChanged } from "./mask-pixels.js";

/**
 * The methods of the editor for masks.
 * @param {Object} s - the state of the editor.
 * @returns {Object} the methods.
 */
export function masksApi(s) {
  return {
    brush: s.brush,
    sam: s.sam,
    /**
     * Give click-to-segment the image on screen and the next one (it prepares them).
     * @param {string|null} id - the image.
     * @param {string|null} next - the next image, or null.
     */
    segmentImage: (id, next) => s.sam.setImage(id, next),
    /**
     * Draw the option strip of click-to-segment again (the suggestions of the image changed).
     */
    refreshSegment: () => s.sam.refresh(),
    /**
     * Merge the selected polygons and masks of one class into one mask (`J`, one undo step).
     * @returns {boolean} true when they were merged.
     */
    merge: () => mergeSelected(s),
    /**
     * Cut the selected mask into one mask per separate piece (`Shift+J`, one undo step).
     * @returns {boolean} true when it was split.
     */
    split: () => splitSelected(s),
    /**
     * Give the PNG a save sends for a mask: none when its pixels are the stored ones.
     * @param {Object} item - the mask as saved now.
     * @param {Object|null} before - the same mask at the last save, or null when it is new.
     * @param {string} url - the address of its stored PNG (its image may no longer be on screen).
     * @returns {Promise<string|null>} the PNG in base64, or null.
     */
    async maskPng(item, before, url) {
      if (!maskChanged(item, before)) {
        return null;
      }
      const bits = await s.layer.pixelsOf(item, url);
      return bits ? s.layer.encode(bits) : null;
    },
    /**
     * Read the stored PNG of a mask of any image onto the grid of the image on screen.
     * @param {string} url - the address of the PNG.
     * @returns {Promise<{bits: Object, bbox: number[], area: number}|null>} the pixels of a new mask (`bits` and its
     *   extent), or null when the file cannot be read or has no pixel set.
     */
    async readMask(url) {
      const bits = await s.layer.decode(url);
      return bits ? { bits, ...bitsExtent(bits) } : null;
    }
  };
}
