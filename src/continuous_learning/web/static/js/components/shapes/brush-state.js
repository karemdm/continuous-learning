/**
 * The state of a brush: one object that every function of the brush receives (`s`).
 * @module components/shapes/brush-state
 */

import { readSetting } from "../../shell/store.js";
import { FINGER_KEY, readNumber, SIZE_KEY, SMOOTH_KEY } from "./brush-config.js";
import { SIZE_DEFAULT, SIZE_MAX, SIZE_MIN, SMOOTH_DEFAULT, SMOOTH_MAX } from "./mask-pixels.js";

/**
 * Make the state of a brush: the tool, the size, the stroke being painted, the pen and the ring.
 * @param {Object} host - what `createMaskBrush` received.
 * @returns {Object} the state, shared by every function of the brush (the elements are added by `buildBrushDom`).
 */
export function createState(host) {
  return {
    host,
    surface: host.surface,
    layer: host.layer,
    tool: "select",
    size: readNumber(SIZE_KEY, SIZE_DEFAULT, SIZE_MIN, SIZE_MAX),
    smooth: readNumber(SMOOTH_KEY, SMOOTH_DEFAULT, 0, SMOOTH_MAX),
    underFinger: readSetting(FINGER_KEY, "off") === "on",
    /** Where the ring is: relative `[x, y]`, or null before the pointer or a key placed it. */
    cursor: null,
    /** The last stamp, for Shift+click. */
    lastStamp: null,
    pen: false,
    penSeenAt: -Infinity,
    /** The stroke being painted, or null. */
    stroke: null,
    /** The values of a stroke on the whole grid, kept between strokes (cleared where the last one went). */
    buffer: new Uint8Array(0),
    fingers: new Set(),
    showRing: false,
    /** The keys moved the ring last (the HUD then says whether the pen is up or down). */
    byKeys: false,
  };
}
