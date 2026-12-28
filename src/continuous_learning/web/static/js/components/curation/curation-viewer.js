/**
 * The images of a Curation selection shown large: the lightbox on an image of a grid (arrows, its label, the flag
 * with its note, the tags and **Open in Label**), as the viewer of Data. The labels are not edited here.
 * @module components/curation/curation-viewer
 */

import { el } from "../../shell/dom.js";
import { t } from "../../shell/i18n.js";
import { openImageInLabel } from "../../shell/image-filter.js";
import { SHAPE_TYPES } from "../../shell/types.js";
import { stackParts } from "../data/data-flags.js";
import { createFlagRow } from "../flag-row.js";
import { describeImage } from "../grid/grid-cells.js";
import { applyFlagChange, paintTileFlag, sendFlag } from "../image-flags.js";
import { applyTagChange, paintTileTags } from "../image-tags.js";
import { createLabelOverlay } from "../label/label-overlay.js";
import { openLightbox } from "../lightbox.js";
import { createTagEditor } from "../tag-editor.js";
import { keepCurationPlace } from "./curation-return.js";

/**
 * Draw again the tiles of the images that changed, so the grid shows a flag or a tag made in the viewer.
 * @param {Object} grid - the grid of the tab.
 * @param {Object[]} changed - the images that changed.
 * @param {Function} paint - draws one tile from its element and its image.
 */
function repaintTiles(grid, changed, paint) {
  for (const image of changed) {
    const cell = grid.element.querySelector(`[data-id="${CSS.escape(image.id)}"]`);
    if (cell) {
      paint(cell, image);
    }
  }
}

/**
 * Make the parts under the picture: the flag row and the tag panel, written into the images already on screen.
 * @param {Object} s - the state of the tab (`project`).
 * @param {Object} grid - the grid whose images they change.
 * @returns {{element: HTMLElement, show: Function}} the parts, one above the other.
 */
function viewerParts(s, grid) {
  const flag = createFlagRow({
    id: "flag-note-viewer",
    save: (change, failure) => sendFlag(s.project.id, change, failure, (done) => repaintTiles(grid, applyFlagChange(grid.loadedImages(), done), paintTileFlag)),
  });
  const editor = createTagEditor({ projectId: s.project.id, onChange: (change) => repaintTiles(grid, applyTagChange(grid.loadedImages(), change), paintTileTags) });
  const tags = { element: el("section", { class: "lightbox-tags", "aria-label": t("ui.tags.title") }, editor.element), show: (image) => editor.show(image ? [image] : []) };
  return stackParts(flag, tags);
}

/**
 * Open one image on the Label screen, keeping the place of the tab so that Back finds it again.
 * @param {Object} s - the state of the tab.
 * @param {Object} grid - the grid the image was opened from.
 * @param {{id: string, task?: number|null}} image - the image.
 */
function openInLabel(s, grid, image) {
  keepCurationPlace(s, grid, image);
  openImageInLabel(s.project.id, image);
}

/**
 * Open the lightbox on an image of a grid of the tab.
 * @param {Object} s - the state of the tab (`project`, `classes`).
 * @param {Object} grid - the grid whose images it moves through.
 * @param {number} index - the position of the image to open.
 * @param {Function} [onClose] - called with the position last shown; none gives the focus back to that tile.
 */
export function viewImage(s, grid, index, onClose = (last) => grid.focusIndex(last)) {
  if (grid.imageAt(index) === null) {
    return;
  }
  const classes = new Map(s.classes.map((item) => [item.id, item]));
  openLightbox({
    index,
    imageAt: grid.imageAt,
    total: () => grid.state().total,
    loadMore: (index) => grid.loadAt(index),
    readAgain: grid.readAgain,
    onClose,
    describe: (image) => describeImage(image, classes, SHAPE_TYPES.has(s.project.type)),
    extra: viewerParts(s, grid),
    openInLabel: (image) => openInLabel(s, grid, image),
    marks: createLabelOverlay({ projectId: s.project.id, type: s.project.type, classOf: (id) => classes.get(id) ?? null }),
  });
}
