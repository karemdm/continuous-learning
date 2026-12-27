/**
 * The interval bar of a tile in Evaluate: a track from 0 to 1, the 95% interval as a band and the value as a point.
 * It is a decoration: the tile writes the same numbers in words. Every type draws it under the interval of its tiles.
 * @module components/interval-bar
 */

import { svg } from "../shell/dom.js";

/** The width of the bar, in pixels. */
const BAR_WIDTH = 96;

/**
 * Place an interval on the bar of a tile.
 * @param {{value: number, low: number, high: number}} estimate - the value and its interval, in 0..1.
 * @param {number} [width] - the width of the bar in pixels.
 * @returns {{low: number, high: number, point: number}} the x of the band ends and of the point.
 */
export function barPlaces(estimate, width = BAR_WIDTH) {
  const at = (value) => Math.round(Math.min(1, Math.max(0, value)) * width * 10) / 10;
  return { low: at(estimate.low), high: at(estimate.high), point: at(estimate.value) };
}

/**
 * Draw the interval bar of a tile (decoration: its text is in the tile).
 * @param {{value: number, low: number, high: number}} estimate - the value and its interval, in 0..1.
 * @returns {SVGElement} the bar.
 */
export function intervalBar(estimate) {
  const place = barPlaces(estimate);
  const root = svg("svg", { class: "interval-bar", width: BAR_WIDTH + 12, height: 14, viewBox: `-6 -3 ${BAR_WIDTH + 12} 14`, "aria-hidden": "true", focusable: "false" });
  root.append(svg("rect", { class: "interval-track", x: 0, y: 2, width: BAR_WIDTH, height: 4, rx: 2 }), svg("rect", { class: "interval-band", x: place.low, y: 2, width: Math.max(1, place.high - place.low), height: 4, rx: 2 }), svg("circle", { class: "interval-point", cx: place.point, cy: 4, r: 5 }));
  return root;
}
