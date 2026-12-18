/**
 * The images of a Curation selection shown large: the lightbox on an image of a grid (arrows, its label and **Open
 * in Label**). It shows; nothing is edited here.
 * @module components/curation/curation-viewer
 */

import { openImageInLabel } from "../../shell/image-filter.js";
import { SHAPE_TYPES } from "../../shell/types.js";
import { describeImage } from "../grid/grid-cells.js";
import { createLabelOverlay } from "../label-overlay.js";
import { openLightbox } from "../lightbox.js";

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
    onClose,
    describe: (image) => describeImage(image, classes, SHAPE_TYPES.has(s.project.type)),
    openInLabel: (image) => openImageInLabel(s.project.id, image),
    marks: createLabelOverlay({ projectId: s.project.id, type: s.project.type, classOf: (id) => classes.get(id) ?? null }),
  });
}
