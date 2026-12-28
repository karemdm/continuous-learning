/**
 * The images selected in a grid, all of them: after "Select all" the selection holds pages the grid has not read,
 * and an action on the selection (class, tags, flag, keep to measure) must reach those too.
 * @module components/selected-images
 */

import { t } from "../shell/i18n.js";
import { showToast } from "../shell/toast.js";

/** The most ids the API takes in one call. */
export const PIECE_MAX = 10_000;

/**
 * Read the selected images in full, saying so when they cannot be read.
 * @param {{readSelected: Function}} grid - the image grid.
 * @returns {Promise<Array<Object>|null>} the images, or null when they could not be read (a toast says so).
 */
export async function readSelectedImages(grid) {
  const images = await grid.readSelected();
  if (images === null) {
    showToast(t("ui.data.selection.read_failed"), { kind: "error" });
  }
  return images;
}

/**
 * Cut a list of ids into the pieces the API takes in one call.
 * @param {string[]} ids - the ids.
 * @param {number} [size] - the most ids of a piece.
 * @returns {string[][]} the pieces, in order (one empty piece for no ids).
 */
export function idPieces(ids, size = PIECE_MAX) {
  const pieces = [];
  for (let at = 0; at < ids.length; at += size) {
    pieces.push(ids.slice(at, at + size));
  }
  return pieces.length > 0 ? pieces : [[]];
}

/**
 * Send ids to a route piece by piece, one piece after the other, and keep every answer.
 * @param {string[]} ids - the ids.
 * @param {Function} send - called with one piece of ids; resolves with the answer of the route.
 * @param {{size?: number, onPiece?: Function}} [options] - `size`: the most ids of a piece; `onPiece`: called
 *   after each piece with the number of ids sent so far.
 * @returns {Promise<Array<*>>} the answers, in order (one for no ids).
 */
export async function answersInPieces(ids, send, { size = PIECE_MAX, onPiece = null } = {}) {
  const answers = [];
  let sent = 0;
  for (const piece of idPieces(ids, size)) {
    answers.push(await send(piece));
    sent += piece.length;
    onPiece?.(sent);
  }
  return answers;
}

/**
 * Send ids to a route piece by piece and gather the ids each answer gives back.
 * @param {string[]} ids - the ids.
 * @param {Function} send - called with one piece of ids; resolves with the ids the answer lists.
 * @returns {Promise<string[]>} the ids of every answer, in order.
 */
export async function sendInPieces(ids, send) {
  return (await answersInPieces(ids, send)).flat();
}
