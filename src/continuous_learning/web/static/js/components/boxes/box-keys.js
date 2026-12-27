/**
 * Pure rules of the keys of the Label screen of boxes that depend on what is selected (docs/UX.md 4.1).
 *
 * Enter answers like the button on screen, as in CVAT: with a suggested box selected (and no box of the person), the
 * strip shows "Accept (Enter or A)", so Enter accepts it, also in its Correct state (it is then accepted as
 * `corrected`); only with nothing to answer does Enter with the Box tool add a box in the middle of the view.
 * "Mark complete" says that nothing else is on the image, which a suggestion nobody answered contradicts: it waits until
 * every suggestion of the image is accepted or rejected.
 * @module components/boxes/box-keys
 */

/**
 * Tell what Enter does.
 * @param {Object} state - what the screen has.
 * @param {boolean} state.suggestion - a suggested box is selected and waits for an answer.
 * @param {boolean} state.boxSelected - a box of the person is selected.
 * @param {string} state.tool - the active tool (`select`, `box`, `polygon`, `pan`).
 * @returns {"accept"|"add"|null} accept the suggestion, add a box (or a polygon), or nothing.
 */
export function enterAction({ suggestion, boxSelected, tool }) {
  if (suggestion && !boxSelected) {
    return "accept";
  }
  return tool === "box" || tool === "polygon" ? "add" : null;
}

/**
 * Tell why the image cannot be marked complete yet: suggestions of it wait for an answer.
 * @param {boolean} marking - true when the image would become complete (taking the mark off is always allowed).
 * @param {{shown: number, total: number, acceptable?: number}} tally - the suggestions of the image that wait, shown
 *   by the slider and all, and the Likely ones on screen that "Accept Likely" would answer.
 * @returns {"likely"|"shown"|"hidden"|null} every one that waits is a Likely one on screen (one click can accept them
 *   and mark the image), some are on screen, all of them are hidden by the slider or the levels, or nothing stops
 *   the mark.
 */
export function completeBlocker(marking, tally) {
  if (!marking || tally.total === 0) {
    return null;
  }
  if (tally.acceptable === tally.total) {
    return "likely";
  }
  return tally.shown > 0 ? "shown" : "hidden";
}
