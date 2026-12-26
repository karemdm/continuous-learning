/**
 * The geometry of the boxes of the Label screen, relative to the image: the handles, the clamp to the image, the resize of a side or a corner, the choice of a handle under a finger, the next id and the opacity steps.
 * @module components/boxes/box-geometry
 */

/** The eight handles of a selected box: corners and sides. */
export const HANDLES = ["nw", "n", "ne", "e", "se", "s", "sw", "w"];
/** The stops of the `O` key (fill opacity in percent), the same for every kind of shape. */
export const OPACITY_STEPS = [0, 20, 35, 70, 100];
/** A finger moves less than this before a touch stops being a tap (a fingertip is not a mouse pointer). */
export const TAP_TOUCH_PX = 8;
/** A hit area of a handle on touch, and the size under which a box keeps only its corners. */
export const TOUCH_HIT_PX = 44;
/** The hit area of a handle with a mouse; a box under twice this on a side keeps only its corners. */
const MOUSE_HIT_PX = 24;
const MIN_IMAGE_PX = 6;
const CORNERS = ["nw", "ne", "se", "sw"];
/** From this many boxes on one image the outlines take the thin step (1.5 px and a 1 px halo). */
export const DENSE_BOXES_FROM = 41;

/**
 * Give the next stop of the opacity cycle, starting from the value now.
 * @param {number} value - the opacity now, 0 to 100.
 * @returns {number} the first stop above it, or 0 after the last one.
 */
export function nextOpacity(value) {
  return OPACITY_STEPS.find((step) => step > value) ?? OPACITY_STEPS[0];
}

/**
 * Move an index by a step and go round at the ends of a list.
 * @param {number} index - the position now, in 0 to length - 1.
 * @param {number} step - how far to move, 1 or -1.
 * @param {number} length - the size of the list, at least 1.
 * @returns {number} the new position, in 0 to length - 1.
 */
export function cycleIndex(index, step, length) {
  return (index + step + length) % length;
}

/**
 * Pick the handle a finger meant: the nearest one within reach, so overlapping hit areas never take a wrong one.
 * A box under 44 px on a side keeps only its corners, and the reach is at most a third of its smaller side, so
 * the middle of a small box still moves it.
 * @param {{left: number, top: number, width: number, height: number}} rect - the box on screen.
 * @param {number} x - the finger, screen pixels.
 * @param {number} y - the finger, screen pixels.
 * @returns {string|null} one of `HANDLES`, or null when the finger is not on a handle.
 */
export function pickHandle(rect, x, y) {
  const reach = Math.min(TOUCH_HIT_PX / 2, Math.min(rect.width, rect.height) / 3);
  let best = null;
  let bestDistance = Infinity;
  for (const handle of handlesFor(rect.width, rect.height, true)) {
    const hx = rect.left + (handle.includes("w") ? 0 : handle.includes("e") ? rect.width : rect.width / 2);
    const hy = rect.top + (handle.includes("n") ? 0 : handle.includes("s") ? rect.height : rect.height / 2);
    const distance = Math.hypot(x - hx, y - hy);
    if (distance <= reach && distance < bestDistance) {
      best = handle;
      bestDistance = distance;
    }
  }
  return best;
}

/**
 * List the handles a selected box shows: under a finger a box under 44 px on a side keeps only its corners, and with a
 * mouse a box under 48 px, where the hit areas of the sides would cover the corners and most of the box.
 * @param {number} width - the box on screen, pixels.
 * @param {number} height - the box on screen, pixels.
 * @param {boolean} coarse - true for a finger (touch or a phone screen).
 * @returns {string[]} all eight, or only the corners of a small box.
 */
export function handlesFor(width, height, coarse) {
  const small = coarse ? TOUCH_HIT_PX : 2 * MOUSE_HIT_PX;
  return width < small || height < small ? CORNERS : HANDLES;
}

/**
 * Give an id no box of the image has used yet in this session.
 * @param {Iterable<string>} taken - the ids seen on the image (now and in its history).
 * @returns {string} `o<n>`, one more than the largest number taken.
 */
export function nextBoxId(taken) {
  let top = 0;
  for (const id of taken) {
    const match = /^o(\d+)$/.exec(id);
    if (match) {
      top = Math.max(top, Number(match[1]));
    }
  }
  return `o${top + 1}`;
}

/**
 * Keep a box inside the image and at least the minimum size.
 * @param {number[]} bbox - `[x, y, w, h]` relative.
 * @param {number} minW - the smallest width, relative.
 * @param {number} minH - the smallest height, relative.
 * @returns {number[]} the box inside `[0, 1]`.
 */
export function clampBox([x, y, w, h], minW, minH) {
  const width = Math.min(1, Math.max(minW, w));
  const height = Math.min(1, Math.max(minH, h));
  return [Math.min(1 - width, Math.max(0, x)), Math.min(1 - height, Math.max(0, y)), width, height];
}

/**
 * Place a moving edge against the fixed one on the same axis: the box follows the pointer, so an edge dragged past the
 * fixed one flips (the dragged side becomes the opposite one) and the box never gets under the minimum size.
 * @param {number} fixed - the edge that does not move, in `[0, 1]`.
 * @param {number} moving - where the pointer put the other edge, before the limits.
 * @param {number} min - the smallest size, relative.
 * @returns {number[]} the two edges, the lower one first.
 */
function spanEdges(fixed, moving, min) {
  const edge = Math.min(1, Math.max(0, moving));
  if (edge >= fixed) {
    const high = Math.min(1, Math.max(edge, fixed + min));
    return [Math.min(fixed, high - min), high];
  }
  const low = Math.max(0, Math.min(edge, fixed - min));
  return [low, Math.max(fixed, low + min)];
}

/**
 * Move one side or corner of a box.
 * @param {number[]} bbox - `[x, y, w, h]` before the drag.
 * @param {string} handle - one of `HANDLES`.
 * @param {number} dx - horizontal move, relative.
 * @param {number} dy - vertical move, relative.
 * @param {number} minW - the smallest width, relative.
 * @param {number} minH - the smallest height, relative.
 * @returns {number[]} the new box; a side dragged past the opposite one flips the box (it follows the pointer, as in
 *   CVAT) and the box never gets under the minimum size.
 */
export function resizeBox([x, y, w, h], handle, dx, dy, minW, minH) {
  let [left, right] = [x, x + w];
  let [top, bottom] = [y, y + h];
  if (handle.includes("w")) {
    [left, right] = spanEdges(right, x + dx, minW);
  } else if (handle.includes("e")) {
    [left, right] = spanEdges(left, x + w + dx, minW);
  }
  if (handle.includes("n")) {
    [top, bottom] = spanEdges(bottom, y + dy, minH);
  } else if (handle.includes("s")) {
    [top, bottom] = spanEdges(top, y + h + dy, minH);
  }
  return [left, top, right - left, bottom - top];
}

/**
 * Give the shift that moves several boxes together and keeps every one of them inside the image: the boxes keep
 * their places relative to each other, so the group stops as a whole at the edge.
 * @param {number[][]} bboxes - the boxes `[x, y, w, h]`, relative.
 * @param {number} dx - the shift asked to the right, relative.
 * @param {number} dy - the shift asked down, relative.
 * @returns {number[]} `[dx, dy]`, held back where a box would leave the image.
 */
export function groupShift(bboxes, dx, dy) {
  const left = Math.min(...bboxes.map(([x]) => x));
  const top = Math.min(...bboxes.map(([, y]) => y));
  const right = Math.max(...bboxes.map(([x, , w]) => x + w));
  const bottom = Math.max(...bboxes.map(([, y, , h]) => y + h));
  return [Math.min(1 - right, Math.max(-left, dx)), Math.min(1 - bottom, Math.max(-top, dy))];
}

/**
 * Move a box.
 * @param {number[]} bbox - `[x, y, w, h]`, relative.
 * @param {number} dx - to the right, relative.
 * @param {number} dy - down, relative.
 * @returns {number[]} the box moved.
 */
export function shiftBox([x, y, w, h], dx, dy) {
  return [x + dx, y + dy, w, h];
}

/**
 * Give the smallest width of a box, relative to the image on screen.
 * @param {{size: {width: number, height: number}}} s - a state with the size of the image on screen.
 * @returns {number} the width.
 */
export function minW(s) {
  return Math.min(1, MIN_IMAGE_PX / s.size.width);
}

/**
 * Give the smallest height of a box, relative to the image on screen.
 * @param {{size: {width: number, height: number}}} s - a state with the size of the image on screen.
 * @returns {number} the height.
 */
export function minH(s) {
  return Math.min(1, MIN_IMAGE_PX / s.size.height);
}

/**
 * Place an element over a relative box.
 * @param {HTMLElement} node - the element.
 * @param {number[]} bbox - `[x, y, w, h]`.
 */
export function place(node, [x, y, w, h]) {
  node.style.left = `${x * 100}%`;
  node.style.top = `${y * 100}%`;
  node.style.width = `${w * 100}%`;
  node.style.height = `${h * 100}%`;
}
