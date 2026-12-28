/**
 * The words of the Label screen of boxes when it labels polygons and masks: the screen and the Shapes
 * list read their texts through `wordsFor`, which gives the `ui.shapes.*` text of a `ui.boxes.*` key (and the
 * `ui.shapes.draw.*` text of a `ui.draw.*` key of the phone's draw mode) in a segmentation type ("Delete shape"
 * instead of "Delete box") and the box text everywhere else.
 * @module components/shapes/shape-words
 */

import { hasText, t } from "../../shell/i18n.js";

const BOXES = "ui.boxes.";
const DRAW = "ui.draw.";
const SHAPES = "ui.shapes.";
/** The hints outside `ui.boxes.*` that say "box" for a type of boxes: each has its text of shapes under `ui.shapes.`. */
const HINTS = new Set(["ui.label.progress.hint", "ui.picker.count_hint", "ui.review.segment_hint.labeled", "ui.review.segment_hint.to_label", "ui.status.hint.in_progress", "ui.status.empty.in_progress", "ui.labelerrors.hint", "ui.evaluate.errors.kind.extra"]);

/**
 * Give the key a segmentation type reads instead of a key of boxes.
 * @param {string} key - a text key, for example `ui.boxes.delete`.
 * @returns {string} `ui.shapes.delete` (or `ui.shapes.draw.peek` for `ui.draw.peek`) when that text (or its
 *   plural forms) exists, else the key itself; a key of `HINTS` gives
 *   `ui.shapes.` and the rest (`ui.shapes.picker.count_hint`).
 */
export function shapeKey(key) {
  const tail = key.startsWith(BOXES) ? key.slice(BOXES.length) : key.startsWith(DRAW) || HINTS.has(key) ? key.slice("ui.".length) : null;
  if (tail === null) {
    return key;
  }
  const other = SHAPES + tail;
  return hasText(other) || hasText(`${other}.other`) ? other : key;
}

/**
 * Make the translate function of a type.
 * @param {boolean} shapes - true in a segmentation type (polygons and masks).
 * @returns {Function} `(key, params) => text`, like `t`.
 */
export function wordsFor(shapes) {
  return shapes ? (key, params = {}) => t(shapeKey(key), params) : t;
}

/**
 * Say how a box, polygon or mask got its label, in the feminine form where the language has one ("definida por
 * você"), as these words are feminine in Portuguese.
 * @param {string} [source] - the source of the label (`human`, `corrected`, `imported`...).
 * @returns {string} the text of the source.
 */
export function sourceOfShape(source = "human") {
  const feminine = `ui.label.source.${source}_f`;
  return t(hasText(feminine) ? feminine : `ui.label.source.${source}`);
}
