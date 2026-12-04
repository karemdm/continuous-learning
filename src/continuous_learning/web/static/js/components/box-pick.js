/**
 * Which box a click takes when boxes overlap (issue #627), the same rule for the boxes of a person and for the
 * suggested ones: the smallest box under the pointer comes first (a box inside another one can always be
 * reached), a press keeps the selected box when it is under the pointer (so a large selected box can be dragged
 * from anywhere inside it), and a click that does not move goes on to the next box under the pointer, smallest
 * first and round again (a repeated click walks every box at that point). With the Box tool a click on a box selects
 * it too (issue #646, `boxToolClick`). Pure functions: no DOM.
 * @module components/box-pick
 */

/**
 * Give the boxes under a point, the smallest first (a tie keeps the order given).
 * @param {Array<{id: string, bbox: number[]}>} items - the boxes that can be clicked (hidden ones left out).
 * @param {{x: number, y: number}} point - the point, relative to the image.
 * @returns {string[]} the ids of the boxes that hold the point.
 */
export function boxesUnder(items, point) {
  return items
    .map((item, order) => ({ id: item.id, bbox: item.bbox, order }))
    .filter(({ bbox: [x, y, w, h] }) => point.x >= x && point.x <= x + w && point.y >= y && point.y <= y + h)
    .sort((a, b) => a.bbox[2] * a.bbox[3] - b.bbox[2] * b.bbox[3] || a.order - b.order)
    .map((item) => item.id);
}

/**
 * Give the box a press takes: the selected one when it is under the pointer, else the smallest one there.
 * @param {string[]} under - the ids of the boxes under the pointer, smallest first (`boxesUnder`).
 * @param {string|null} selectedId - the box selected before the press.
 * @returns {string|null} the id, or null when no box is under the pointer.
 */
export function pressTarget(under, selectedId) {
  if (under.length === 0) {
    return null;
  }
  return under.includes(selectedId) ? selectedId : under[0];
}

/**
 * Give the box a click (a press that did not move) leaves selected: the next box under the pointer after the one
 * selected before the press, smallest first and round again; the press target when that box was not under it.
 * @param {string[]} under - the ids of the boxes under the pointer, smallest first (`boxesUnder`).
 * @param {string|null} selectedId - the box selected before the press.
 * @returns {string|null} the id, or null when no box is under the pointer.
 */
export function clickTarget(under, selectedId) {
  const at = under.indexOf(selectedId);
  if (at === -1) {
    return pressTarget(under, selectedId);
  }
  return under[(at + 1) % under.length];
}

/**
 * Give the order in which boxes are drawn: the largest first, so a smaller box lies on top of the one around it.
 * @param {Array<{id: string, bbox: number[]}>} items - the boxes.
 * @returns {Array<{id: string, bbox: number[]}>} the same boxes, largest first (a tie keeps the order given).
 */
export function drawOrder(items) {
  return items
    .map((item, order) => ({ item, order }))
    .sort((a, b) => b.item.bbox[2] * b.item.bbox[3] - a.item.bbox[2] * a.item.bbox[3] || a.order - b.order)
    .map(({ item }) => item);
}

/**
 * Tell what a click (a press that did not move) does with the Box tool (issue #646). As in Label Studio and
 * Roboflow, a click on a box selects it, also with the Box tool, so a suggestion can be answered without changing
 * tools: the suggestions come first (they lie on top, as with the Select tool), then the boxes of the person. A drag
 * always draws, also from inside a box (a part inside an object), and a click on empty space places the first
 * corner of a box drawn with two clicks; once that corner is placed, the next click closes the box wherever it lands.
 * @param {Object} state - what is under the pointer.
 * @param {boolean} state.corner - the first corner of a box drawn with two clicks is placed.
 * @param {boolean} state.suggestion - a suggested box that waits for an answer is under the pointer.
 * @param {boolean} state.box - a box of the person is under the pointer.
 * @returns {"close"|"suggestion"|"box"|"corner"} close the box, select a suggestion, select a box, or place the
 *   first corner.
 */
export function boxToolClick({ corner, suggestion, box }) {
  if (corner) {
    return "close";
  }
  if (suggestion) {
    return "suggestion";
  }
  return box ? "box" : "corner";
}
