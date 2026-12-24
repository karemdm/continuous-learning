/**
 * The place a screen keeps in memory before an image is opened in Label, so that the way back (Back of the browser)
 * finds it again: kept once, taken once, and only by the screen of the same project.
 * @module shell/place-memory
 */

/**
 * Build the memory of one screen.
 * @returns {{keep: Function, take: Function}} `keep(place)` remembers a place (its `projectId` says whose it is);
 *   `take(projectId)` gives it back once, or null when it is another project's or there is none.
 */
export function placeMemory() {
  let kept = null;
  return {
    keep(place) {
      kept = place;
    },
    take(projectId) {
      const found = kept;
      kept = null;
      return found !== null && found.projectId === projectId ? found : null;
    },
  };
}
