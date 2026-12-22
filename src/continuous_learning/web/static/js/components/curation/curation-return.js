/**
 * The way back from Label to the place of Curation an image was opened from: the check, the scope and the limits,
 * the selection (a cluster or region when it is one), the gallery when it was open and the image itself. It is kept
 * in memory, once, for the next Curation tab of that project (Back of the browser).
 * @module components/curation/curation-return
 */

/**
 * The place kept, until the next Curation tab of its project takes it.
 * @type {Object|null}
 */
let kept = null;

/**
 * Remember where Curation stands before an image is opened in Label.
 * @param {Object} s - the state of the tab.
 * @param {{indexOf: Function}} grid - the grid the image was opened from (the tab's or the gallery's).
 * @param {{id: string}} image - the image opened.
 */
export function keepCurationPlace(s, grid, image) {
  kept = {
    projectId: s.project.id,
    check: s.check,
    task: s.task,
    limits: { ...s.limits },
    ids: [...s.ids],
    source: s.source,
    gallery: s.gallery !== null,
    group: s.gallery?.group ?? null,
    imageId: image.id,
    index: grid.indexOf(image.id),
  };
}

/**
 * Take the place kept for this project, if any (it is forgotten either way).
 * @param {string} projectId - the project the Curation tab shows.
 * @returns {Object|null} the place, or null.
 */
export function takeCurationPlace(projectId) {
  const found = kept;
  kept = null;
  return found !== null && found.projectId === projectId ? found : null;
}
