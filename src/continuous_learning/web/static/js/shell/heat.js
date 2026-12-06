/**
 * The colours of a score map of the anomaly type: the seven stops of the heat ramp (`--heat-1` to `--heat-7` of
 * `tokens.css`) read as numbers, a value from 0 to 1 turned into a colour, and a whole grid turned into pixels.
 * Pure functions with no page and no request, tested alone. The scale is the one of the version (the server sends
 * values already placed on it), so the same colour means the same thing on every image.
 * @module shell/heat
 */

/** The names of the custom properties that hold the stops of the ramp, dark to bright. */
export const HEAT_TOKENS = ["--heat-1", "--heat-2", "--heat-3", "--heat-4", "--heat-5", "--heat-6", "--heat-7"];

/**
 * Read a colour written as `#rrggbb`.
 * @param {string} text - the colour.
 * @returns {number[]} `[r, g, b]`, 0 to 255 (black when the text is not a six digit hex colour).
 */
export function parseHex(text) {
  const found = /^#([0-9a-f]{2})([0-9a-f]{2})([0-9a-f]{2})$/i.exec(String(text).trim());
  return found ? [1, 2, 3].map((index) => Number.parseInt(found[index], 16)) : [0, 0, 0];
}

/**
 * Give the colour of a value on the ramp, mixing the two stops it falls between.
 * @param {number[][]} stops - the colours of the ramp, `[r, g, b]` each, dark to bright.
 * @param {number} value - 0 (like Normal) to 1 (most different); anything outside is clamped.
 * @returns {number[]} `[r, g, b]`, rounded.
 */
export function rampColor(stops, value) {
  const clamped = Math.min(1, Math.max(0, Number.isFinite(value) ? value : 0));
  const position = clamped * (stops.length - 1);
  const low = Math.min(stops.length - 2, Math.floor(position));
  const share = position - low;
  return stops[low].map((channel, index) => Math.round(channel + (stops[low + 1][index] - channel) * share));
}

/**
 * Turn the values of a map into RGBA pixels, one per patch, row by row.
 * @param {number[][]} stops - the colours of the ramp.
 * @param {number[]} values - the patch grid row by row, 0 to 1.
 * @returns {Uint8ClampedArray} `4 * values.length` numbers, fully opaque (the layer sets the opacity).
 */
export function gridPixels(stops, values) {
  const pixels = new Uint8ClampedArray(values.length * 4);
  values.forEach((value, index) => {
    const [red, green, blue] = rampColor(stops, value);
    pixels.set([red, green, blue, 255], index * 4);
  });
  return pixels;
}
