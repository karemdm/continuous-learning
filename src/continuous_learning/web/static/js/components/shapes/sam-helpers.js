/**
 * Pure helpers of click-to-segment: drags, boxes, candidate keys, the body of a decode and the polygons of a trace.
 * @module components/shapes/sam-helpers
 */

import { formatNumber } from "../../shell/format.js";
import { withRings } from "./polygon-geometry.js";
import { DEFAULT_ENGINE, DRAG_PX, HINTS, NAMES, POPOVER_GAP, WIDE_SHARE } from "./sam-config.js";

/**
 * Tell whether a pointer moved far enough to be a drag.
 * @param {number[]} from - where it went down, screen `[x, y]`.
 * @param {number[]} to - where it is now, screen `[x, y]`.
 * @returns {boolean} true past `DRAG_PX`.
 */
export function isDrag(from, to) {
  return Math.hypot(to[0] - from[0], to[1] - from[1]) > DRAG_PX;
}

/**
 * Turn two corners into a box inside the image.
 * @param {number[]} a - a relative corner.
 * @param {number[]} b - the opposite one.
 * @returns {number[]} `[x0, y0, x1, y1]` between 0 and 1, the smaller corner first.
 */
export function relativeBox(a, b) {
  const clamp = (value) => Math.min(1, Math.max(0, value));
  return [clamp(Math.min(a[0], b[0])), clamp(Math.min(a[1], b[1])), clamp(Math.max(a[0], b[0])), clamp(Math.max(a[1], b[1]))];
}

/**
 * Give the text key of a candidate's name.
 * @param {number} index - its place, smallest first.
 * @param {number} count - how many there are.
 * @returns {string} "Part", "Piece" or "Whole" for three, "Mask" for one.
 */
export function candidateKey(index, count) {
  return count === NAMES.length ? NAMES[index] : "ui.sam.candidate.single";
}

/**
 * Give the text key of the tooltip of a candidate: what it covers.
 * @param {number} index - its place, smallest first.
 * @param {number} count - how many candidates there are.
 * @returns {string} one of `HINTS`, or the tooltip of a lone mask.
 */
export function candidateHint(index, count) {
  return count === HINTS.length ? HINTS[index] : "ui.sam.candidate.single_hint";
}

/**
 * Move to the previous or next candidate, wrapping around.
 * @param {number} index - the one now.
 * @param {number} step - -1 or 1.
 * @param {number} count - how many there are.
 * @returns {number} the new place.
 */
export function stepCandidate(index, step, count) {
  return count > 0 ? (((index + step) % count) + count) % count : 0;
}

/**
 * Write the body of a decode.
 * @param {string} imageId - the image.
 * @param {Array<{point: number[], positive: boolean}>} points - the points, relative.
 * @param {number[]|null} box - the box, relative, or null.
 * @param {string} [component] - the network that decodes (`sam21` or `mobilesam`).
 * @returns {Object} `{image_id, points: [[x, y, label]], box?, component}`.
 */
export function decodeBody(imageId, points, box, component = DEFAULT_ENGINE) {
  const body = { image_id: imageId, component, points: points.map((item) => [item.point[0], item.point[1], item.positive ? 1 : 0]) };
  if (box) {
    body.box = box;
  }
  return body;
}

/**
 * Give the sentence of the pill while the encoder runs or waits for the jobs before it.
 * @param {number|null} seconds - the encoder time `bench` measured for this variant and device, or null.
 * @param {number} [ahead=0] - the jobs the encoding waits for (`ahead` of `GET /api/jobs/{id}`).
 * @returns {{key: string, params: Object}} "waiting for N jobs" while it waits, else "about N s" only when it was
 *   measured.
 */
export function preparingText(seconds, ahead = 0) {
  if (ahead > 0) {
    return { key: "ui.sam.preparing.waiting", params: { count: ahead } };
  }
  if (typeof seconds === "number" && seconds > 0) {
    return { key: "ui.sam.preparing.about", params: { seconds: formatNumber(Math.max(1, Math.round(seconds))) } };
  }
  return { key: "ui.sam.preparing.unknown", params: {} };
}

/**
 * Find a side of a mark where the list of candidates fits: right of it, else left, else below, else above,
 * `POPOVER_GAP` from it and inside the frame.
 * @param {{left: number, top: number, right: number, bottom: number}} mark - in pixels from the top left of the frame.
 * @param {{width: number, height: number}} size - the size of the list.
 * @param {{width: number, height: number}} outer - the size of the frame.
 * @returns {{left: number, top: number}|null} the place of the list, or null when no side has room.
 */
function sideOf(mark, size, outer) {
  const gap = POPOVER_GAP;
  const clamp = (value, room) => Math.min(Math.max(gap, value), Math.max(gap, room - gap));
  const top = clamp((mark.top + mark.bottom) / 2 - size.height / 2, outer.height - size.height);
  const left = clamp((mark.left + mark.right) / 2 - size.width / 2, outer.width - size.width);
  const sides = [
    { left: mark.right + gap, top, fits: mark.right + gap + size.width <= outer.width - gap },
    { left: mark.left - gap - size.width, top, fits: mark.left - gap - size.width >= gap },
    { left, top: mark.bottom + gap, fits: mark.bottom + gap + size.height <= outer.height - gap },
    { left, top: mark.top - gap - size.height, fits: mark.top - gap - size.height >= gap },
  ];
  const side = sides.find((item) => item.fits);
  return side ? { left: side.left, top: side.top } : null;
}

/**
 * Place the list of candidates beside the first mark that leaves room (`sideOf`): the marks go from the whole object
 * to the prompts alone, so a mask that fills the frame still leaves its points in sight. When no mark leaves room
 * the list goes to the corner of the frame farthest from the last mark.
 * @param {Array<{left: number, top: number, right: number, bottom: number}>} marks - in pixels from the top left of
 *   the frame, the widest first.
 * @param {{width: number, height: number}} size - the size of the list.
 * @param {{width: number, height: number}} outer - the size of the frame.
 * @returns {{left: number, top: number}} the place of the list, in pixels from the top left of the frame.
 */
export function placeBeside(marks, size, outer) {
  for (const mark of marks) {
    const place = sideOf(mark, size, outer);
    if (place) {
      return place;
    }
  }
  const last = marks.at(-1);
  const gap = POPOVER_GAP;
  const right = Math.max(gap, outer.width - size.width - gap);
  const bottom = Math.max(gap, outer.height - size.height - gap);
  return {
    left: (last.left + last.right) / 2 > outer.width / 2 ? gap : right,
    top: (last.top + last.bottom) / 2 > outer.height / 2 ? gap : bottom,
  };
}

/**
 * Tell whether a mask covers almost the whole image.
 * @param {number} area - its share of the image (0 to 1).
 * @returns {boolean} true over `WIDE_SHARE`.
 */
export function isWide(area) {
  return area > WIDE_SHARE;
}

/**
 * Give the ids of several new objects: the next free id and the ones after it.
 * @param {string} first - the next free id (`o<n>`).
 * @param {number} count - how many are needed.
 * @returns {string[]} `count` ids, the first one `first`.
 */
export function idsFrom(first, count) {
  const start = Number(/^o(\d+)$/.exec(first)?.[1] ?? 0);
  return Array.from({ length: count }, (_, index) => (index === 0 ? first : `o${start + index}`));
}

/**
 * Turn the polygons the server traced from a candidate into the polygons of the person: simplified by their size on the
 * server, each one holding its full outline and the tolerance (`outline`, `tolerance`) so Simplify can start again from it.
 * @param {Array<{points: number[][], holes: number[][][], outline: number[][][], tolerance: number}>} traced - the
 * polygons of the answer, relative.
 * @param {string} classId - the class they take.
 * @param {string[]} ids - one id for each.
 * @returns {Object[]} the shapes, `kind: "polygon"`, `source: "human"`, with `outline`.
 */
export function polygonsOf(traced, classId, ids) {
  return traced.map((item, index) => {
    const rings = [item.points, ...item.holes];
    return { ...withRings({ id: ids[index], kind: "polygon", class_id: classId, source: "human" }, rings), outline: item.outline, tolerance: item.tolerance };
  });
}

/**
 * Let go of a button the mouse pressed, so Enter and Esc still act on the candidate (a key press keeps the focus).
 * @param {MouseEvent} event - the click.
 * @param {HTMLElement} button - the button.
 */
export function letGo(event, button) {
  if (event.detail > 0) {
    button.blur();
  }
}

/**
 * Move the focus to the canvas, so Enter accepts the candidate: Enter on a focused button presses the button.
 * @param {Object} s - the state of the tool.
 */
export function takeFocus(s) {
  s.host.frame?.focus?.({ preventScroll: true });
}
