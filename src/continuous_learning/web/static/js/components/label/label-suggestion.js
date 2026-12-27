/**
 * The suggestion of the image on the Label screen: reading it from the API (with the three best classes and the
 * three labeled examples the image looks like) and drawing it over the image.
 *
 * A suggestion is a guess of a model, never a label: over the image it is a dashed outline in the colour of its
 * level, so it cannot be taken for a label a person made. The chip with the class and the level in words (never a
 * percentage) is shown once, in the answer bar under the name of the image, not again over the image. Only an action of the person (accept, or a class key) turns it into a label.
 * @module components/label/label-suggestion
 */

import { api } from "../../shell/api.js";
import { typePath } from "../../shell/types.js";

/**
 * @typedef {Object} Suggestion
 * @property {string} image_id - the image.
 * @property {boolean} has_suggestion - false when there is none or a person already labeled the image.
 * @property {number|null} model - the model that guessed.
 * @property {string|null} class_id - the suggested class (the closest one for Don't know).
 * @property {string|null} level - `likely`, `uncertain` or `dont_know`.
 * @property {Array<{class_id: string, score: number}>} top - the three best classes, best first.
 * @property {Array<{image_id: string, class_id: string, similarity: number}>} near - the labeled examples it looks like.
 */

/**
 * Create the reader of suggestions of a project type. It keeps each suggestion it read until `forget` or `clear`;
 * an answer without one is not kept, so an image seen in "To label" shows the suggestion a learning (or an undo in
 * another tab) gave it later, when it opens again in "Suggestions to review".
 * @param {Object} options - how it works.
 * @param {string} options.projectId - the project.
 * @param {string} options.type - the annotation type.
 * @returns {{load: Function, forget: Function, clear: Function}} `load(imageId, includeReference)` gives the suggestion
 *   (null when it could not be read; the suggestion of an image kept to measure only with `includeReference`),
 *   `forget(imageId)` drops one (it was labeled), `clear()` drops all (a new model).
 */
export function createSuggestions({ projectId, type }) {
  const base = typePath(projectId, type);
  /** @type {Map<string, Promise<Suggestion|null>>} */
  const known = new Map();
  return {
    load(imageId, includeReference = false) {
      const key = `${imageId}|${includeReference ? 1 : 0}`;
      if (!known.has(key)) {
        known.set(
          key,
          api(`${base}/suggestions/${imageId}${includeReference ? "?include_reference=true" : ""}`, { quiet: true }).then(
            (found) => {
              if (!found.has_suggestion) {
                known.delete(key);  // none now is not none later: a learning or an undo can give it one
              }
              return found;
            },
            () => {
              known.delete(key);
              return null;
            },
          ),
        );
      }
      return known.get(key);
    },
    forget(imageId) {
      known.delete(`${imageId}|0`);
      known.delete(`${imageId}|1`);
    },
    clear: () => known.clear(),
  };
}

/**
 * Create the outline of a suggestion on the canvas: a dashed line around the image in the colour of the level. The
 * chip that names the class is not drawn here: the answer bar shows it once.
 * @param {HTMLElement} canvas - the canvas element.
 * @returns {{show: Function, hide: Function}} `show(level)` draws it, `hide()` removes it.
 */
export function createSuggestionOutline(canvas) {
  return {
    show(level) {
      canvas.classList.add("has-suggestion");
      canvas.dataset.level = level;
    },
    hide() {
      canvas.classList.remove("has-suggestion");
      delete canvas.dataset.level;
    },
  };
}
