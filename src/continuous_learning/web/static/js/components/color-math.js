/**
 * Colour maths of the continuous picker: `#rrggbb` <-> hue / saturation / value, and the keyboard steps.
 * Pure functions (no DOM), so they are tested with node.
 * @module components/color-math
 */

const HEX = /^#[0-9a-f]{6}$/i;

/**
 * Keep a number inside a range.
 * @param {number} value - the number.
 * @param {number} low - the smallest allowed.
 * @param {number} high - the biggest allowed.
 * @returns {number} the number, or the nearest limit.
 */
export function clamp(value, low, high) {
  return Math.min(high, Math.max(low, value));
}

/**
 * Tell whether a text is a `#rrggbb` colour.
 * @param {string} text - the text.
 * @returns {boolean} true for `#` and six hexadecimal digits.
 */
export function isHex(text) {
  return HEX.test(text);
}

/**
 * Convert a colour to hue, saturation and value.
 * @param {string} hex - a `#rrggbb` colour.
 * @returns {{h: number, s: number, v: number}} hue 0-360, saturation and value 0-100 (floats).
 */
export function hexToHsv(hex) {
  const [r, g, b] = [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16) / 255);
  const max = Math.max(r, g, b);
  const delta = max - Math.min(r, g, b);
  let h = 0;
  if (delta !== 0) {
    if (max === r) {
      h = ((g - b) / delta) % 6;
    } else if (max === g) {
      h = (b - r) / delta + 2;
    } else {
      h = (r - g) / delta + 4;
    }
    h = (h * 60 + 360) % 360;
  }
  return { h, s: max === 0 ? 0 : (delta / max) * 100, v: max * 100 };
}

/**
 * Convert hue, saturation and value to a colour.
 * @param {number} h - hue 0-360.
 * @param {number} s - saturation 0-100.
 * @param {number} v - value 0-100.
 * @returns {string} a lower case `#rrggbb`.
 */
export function hsvToHex(h, s, v) {
  const sat = clamp(s, 0, 100) / 100;
  const val = clamp(v, 0, 100) / 100;
  const hue = ((h % 360) + 360) % 360;
  return "#" + [5, 3, 1].map((n) => Math.round(channel(n, hue, sat, val) * 255).toString(16).padStart(2, "0")).join("");
}

/**
 * One colour channel of an HSV colour, as a share of 1.
 * @param {number} n - 5 for red, 3 for green, 1 for blue.
 * @param {number} hue - the hue (0-360).
 * @param {number} sat - the saturation (0-1).
 * @param {number} val - the value (0-1).
 * @returns {number} the channel (0-1).
 */
function channel(n, hue, sat, val) {
  const k = (n + hue / 60) % 6;
  return val - val * sat * Math.max(0, Math.min(k, 4 - k, 1));
}

/**
 * Move a 2-D handle (saturation to the right, value up) with a key.
 * @param {string} key - the `KeyboardEvent.key`.
 * @param {boolean} big - true to move by 10 instead of 1 (Shift held).
 * @param {{s: number, v: number}} state - the current saturation and value (0-100).
 * @returns {{s: number, v: number}|null} the new saturation and value, or null when the key does nothing here.
 */
export function areaKey(key, big, state) {
  const step = big ? 10 : 1;
  const move = {
    ArrowRight: [step, 0],
    ArrowLeft: [-step, 0],
    ArrowUp: [0, step],
    ArrowDown: [0, -step],
    PageUp: [0, 10],
    PageDown: [0, -10],
    Home: [-100, 0],
    End: [100, 0],
  }[key];
  if (move === undefined) {
    return null;
  }
  return { s: clamp(Math.round(state.s) + move[0], 0, 100), v: clamp(Math.round(state.v) + move[1], 0, 100) };
}

/**
 * Move the hue handle with a key.
 * @param {string} key - the `KeyboardEvent.key`.
 * @param {boolean} big - true to move by 10 instead of 1 (Shift held).
 * @param {number} hue - the current hue (0-360).
 * @returns {number|null} the new hue (0-360, no wrapping), or null when the key does nothing here.
 */
export function hueKey(key, big, hue) {
  const step = big ? 10 : 1;
  const now = Math.round(hue);
  const next = {
    ArrowRight: now + step,
    ArrowUp: now + step,
    ArrowLeft: now - step,
    ArrowDown: now - step,
    PageUp: now + 10,
    PageDown: now - 10,
    Home: 0,
    End: 360,
  }[key];
  return next === undefined ? null : clamp(next, 0, 360);
}
