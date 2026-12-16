/**
 * The cover of a project tile: a 2x2 mosaic of the first images of the project (one image when it has fewer than
 * four), or an empty placeholder when it has none or they cannot be read. The images are the thumbnails the grid
 * of Data already uses, read once the tile is on screen; the cover is decoration, so it is hidden from screen
 * readers (the name and the counts of the tile say what the project is).
 * @module components/project-cover
 */

import { ApiError, api } from "../shell/api.js";
import { el } from "../shell/dom.js";
import { icon } from "../shell/icons.js";

/** How many images a mosaic shows. */
const MOSAIC = 4;

/**
 * Build the cover of a project: the placeholder at once, the images when they are read.
 * @param {Object} project - the project as the API gave it, with `id` and `images` (its count, or null).
 * @returns {HTMLElement} the cover.
 */
export function projectCover(project) {
  const cover = el("div", { class: "project-cover", "aria-hidden": "true", "data-count": "0" }, icon("image"));
  if ((project.images ?? 0) > 0) {
    fillCover(cover, project.id);
  }
  return cover;
}

/**
 * Read the first images of the project and put their thumbnails in the cover; a failure keeps the placeholder.
 * @param {HTMLElement} cover - the cover.
 * @param {string} projectId - the project.
 * @returns {Promise<void>} resolves when the cover is drawn.
 */
async function fillCover(cover, projectId) {
  let page;
  try {
    page = await api(`/api/projects/${projectId}/images?limit=${MOSAIC}`, { quiet: true });
  } catch (error) {
    if (!(error instanceof ApiError)) {
      throw error;
    }
    return;
  }
  const items = page.items ?? [];
  const shown = items.length >= MOSAIC ? items.slice(0, MOSAIC) : items.slice(0, 1);
  if (shown.length === 0) {
    return;
  }
  cover.dataset.count = String(shown.length);
  cover.replaceChildren(...shown.map((item) => el("img", { src: `/api/images/${item.id}/thumb`, alt: "", loading: "lazy", decoding: "async" })));
}
