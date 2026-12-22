/**
 * The ticks of a list that is read a page at a time: the ids ticked on any page, or "every" image of the list
 * (the pages not shown included).
 * @module shell/choice
 */

/**
 * Say whether an image is ticked (every image is while the whole list is chosen).
 * @param {{every: boolean, chosen: Set<string>}} view - the ticks of the list.
 * @param {string} id - the image.
 * @returns {boolean} true when it is ticked.
 */
export function isChosen(view, id) {
  return view.every || view.chosen.has(id);
}

/**
 * Count the ticked images.
 * @param {{every: boolean, chosen: Set<string>}} view - the ticks of the list.
 * @param {number} total - the images of the list.
 * @returns {number} the whole list while it is all chosen, else the ticked ids of every page.
 */
export function chosenCount(view, total) {
  return view.every ? total : view.chosen.size;
}
