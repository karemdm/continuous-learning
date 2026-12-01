/**
 * The suggestion of the image on the Label screen: reading it from the API (with the three best classes and the
 * three labeled examples the image looks like) and drawing it over the image.
 *
 * A suggestion is a guess of a model, never a label: over the image it is a dashed outline and a chip with the
 * class colour, the class name and the level in words (never a percentage), so it cannot be taken for a label
 * a person made. Only an action of the person (accept, or a class key) turns it into a label.
 * @module components/label-suggestion
 */

import { api } from "../shell/api.js";
import { el } from "../shell/dom.js";
import { typePath } from "../shell/types.js";
import { suggestionChip } from "./provenance-chip.js";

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
 * Create the reader of suggestions of a project type. It keeps what it read until `forget` or `clear`.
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
          api(`${base}/suggestions/${imageId}${includeReference ? "?include_reference=true" : ""}`, { quiet: true }).catch(() => {
            known.delete(key);
            return null;
          }),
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
 * Create the overlay of a suggestion on the canvas: a chip in the corner and a dashed outline around the image.
 * @param {HTMLElement} canvas - the canvas element (the overlay is added to it, outside the zoomed stage, so the
 *   chip keeps its size when the person zooms).
 * @returns {{show: Function, hide: Function}} `show(item, level)` draws it (`item` null for Don't know), `hide()` removes it.
 */
export function createSuggestionOverlay(canvas) {
  const holder = el("div", { class: "suggest-overlay", hidden: true });
  canvas.append(holder);
  return {
    show(item, level) {
      holder.replaceChildren(suggestionChip(item, level, "is-overlay"));
      holder.hidden = false;
      canvas.classList.add("has-suggestion");
      canvas.dataset.level = level;
    },
    hide() {
      holder.hidden = true;
      holder.replaceChildren();
      canvas.classList.remove("has-suggestion");
      delete canvas.dataset.level;
    },
  };
}
