/**
 * Dates, times and numbers in the language of the interface.
 * @module shell/format
 */

import { currentLocale, formatCount, t } from "./i18n.js";

const formatters = new Map();

/**
 * Give the `Intl` formatter of a kind, a language and some options, made once: a list of hundreds of rows writes
 * hundreds of dates and a new formatter costs about eighty times what formatting with a kept one costs.
 * @param {Function} Kind - `Intl.DateTimeFormat`, `Intl.NumberFormat` or `Intl.ListFormat`.
 * @param {Object} options - the options of the formatter.
 * @returns {Object} the formatter for the language in use now.
 */
function formatter(Kind, options) {
  const locale = currentLocale();
  const key = `${Kind.name} ${locale} ${JSON.stringify(options)}`;
  if (!formatters.has(key)) {
    formatters.set(key, new Kind(locale, options));
  }
  return formatters.get(key);
}

/**
 * Format a timestamp of the API (ISO 8601, UTC) for the person reading it.
 * @param {string} iso - for example "2026-11-28T14:03:11Z".
 * @returns {string} for example "28 Nov 2026, 11:03" in the time zone and language of the browser; the raw
 *   text when it is not a date.
 */
export function formatDate(iso) {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) {
    return iso;
  }
  return formatter(Intl.DateTimeFormat, { dateStyle: "medium", timeStyle: "short" }).format(date);
}

/**
 * Format only the day of a timestamp of the API (no time), for a narrow table column.
 * @param {string} iso - for example "2026-11-28T14:03:11Z".
 * @returns {string} for example "28 Nov 2026" in the language of the browser; the raw text when it is not a date.
 */
export function formatDay(iso) {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) {
    return iso;
  }
  return formatter(Intl.DateTimeFormat, { dateStyle: "medium" }).format(date);
}

/**
 * Format a whole number for the person reading it (thousands separator of the language).
 * @param {number} value - the number.
 * @returns {string} for example "5,000" in en and "5.000" in pt.
 */
export function formatNumber(value) {
  return formatCount(value);
}

/**
 * Give the size in pixels of the box around a shape, for a row, a tooltip or a screen reader.
 * @param {number[]} bbox - the box, relative to the image: `[x, y, width, height]`.
 * @param {{width: number, height: number}} size - the size of the image in pixels.
 * @returns {{width: string, height: string}} the whole pixels, written for the language.
 */
export function boxPixels(bbox, size) {
  return { width: formatNumber(Math.round(bbox[2] * size.width)), height: formatNumber(Math.round(bbox[3] * size.height)) };
}

/**
 * Write the size of a box in pixels of the image.
 * @param {number[]} bbox - the box, relative to the image: `[x, y, width, height]`.
 * @param {{width: number, height: number}} size - the size of the image in pixels.
 * @returns {string} for example "142 × 96 px".
 */
export function boxSizeText(bbox, size) {
  return t("ui.boxes.size", boxPixels(bbox, size));
}

/**
 * Join names into a list the way the language writes one: "A, B and C" (conjunction) or "A, B or C" (disjunction).
 * @param {string[]} items - the names, in order.
 * @param {string} [type="conjunction"] - "conjunction" or "disjunction".
 * @returns {string} for example "A, B ou C" in pt.
 */
export function formatList(items, type = "conjunction") {
  return formatter(Intl.ListFormat, { type }).format(items);
}

/**
 * Format a number with a fixed count of decimals (a measure such as 0.93).
 * @param {number} value - the number.
 * @param {number} [digits=2] - the decimals.
 * @returns {string} for example "0.93" in en and "0,93" in pt.
 */
export function formatDecimal(value, digits = 2) {
  return formatter(Intl.NumberFormat, { minimumFractionDigits: digits, maximumFractionDigits: digits }).format(value);
}

/**
 * Format a model score with two decimals, cut and never rounded up: a score below 1 never reads "1.00" and a score
 * at the Likely cut never reads above it.
 * @param {number} value - the score, for example 0.998.
 * @returns {string} for example "0.99" in en and "0,99" in pt (0.826 reads "0.82"; 1 reads "1.00").
 */
export function formatScore(value) {
  // 0.29 * 100 is 28.999…: the tiny step keeps a score that is a whole hundredth
  return formatDecimal(Math.floor(value * 100 + 1e-9) / 100);
}

/**
 * Format a share as a percentage, whole by default.
 * @param {number} fraction - a number from 0 to 1.
 * @param {number} [digits=0] - the most decimals to keep (a tenth: 1).
 * @returns {string} for example "30%" or, with one digit, "99.5%" (the sign and spacing follow the language).
 */
export function formatPercent(fraction, digits = 0) {
  return formatter(Intl.NumberFormat, { style: "percent", maximumFractionDigits: digits }).format(fraction);
}

/**
 * Format the time of day of a moment in the language of the interface.
 * @param {Date} [moment] - the moment (now by default).
 * @returns {string} for example "11:03 AM" in en and "11:03" in pt.
 */
export function formatTime(moment = new Date()) {
  return formatter(Intl.DateTimeFormat, { timeStyle: "medium" }).format(moment);
}

/**
 * Format the zoom of an image in the language of the interface.
 * @param {number} zoom - 1 is "fit".
 * @returns {string} for example "2.5×" in English, "2,5×" in Portuguese.
 */
export function formatZoom(zoom) {
  return `${formatter(Intl.NumberFormat, { maximumFractionDigits: 1 }).format(zoom)}×`;
}

/**
 * Format a time span as a short, rounded phrase of the biggest fitting unit.
 * @param {number} seconds - the span.
 * @returns {string} for example "40 s", "3 min" or "2 h" in the language of the interface.
 */
export function formatDuration(seconds) {
  const [unit, value] =
    seconds < 90 ? ["second", Math.max(1, Math.round(seconds))]
    : seconds < 5400 ? ["minute", Math.round(seconds / 60)]
    : ["hour", Math.round(seconds / 3600)];
  return formatter(Intl.NumberFormat, { style: "unit", unit, unitDisplay: "short" }).format(value);
}

/**
 * Format a time in a video as a clock: minutes and seconds, with the hours when there are some.
 * @param {number} seconds - the time, from 0.
 * @returns {string} for example "0:07", "12:30" or "1:02:05" (whole seconds, rounded down).
 */
export function formatClock(seconds) {
  const whole = Math.max(0, Math.floor(seconds));
  const hours = Math.floor(whole / 3600);
  const minutes = Math.floor((whole % 3600) / 60);
  const rest = String(whole % 60).padStart(2, "0");
  return hours > 0 ? `${hours}:${String(minutes).padStart(2, "0")}:${rest}` : `${minutes}:${rest}`;
}

/**
 * Say where a frame taken from a video comes from.
 * @param {{frame: number, time: number}|null|undefined} video - the `video` of an image of the API.
 * @returns {string} for example "frame 250 · 0:10", or "" for an image that did not come from a video.
 */
export function videoFrameText(video) {
  return video ? t("ui.data.video.frame", { frame: formatNumber(video.frame), time: formatClock(video.time) }) : "";
}

/**
 * Give the name of the last folder (or file) of a path, so a report says "MT_Crack" and not the whole path.
 * @param {string|null|undefined} path - a path written with `/` or `\`, with or without a final separator.
 * @returns {string} the last part, or the path itself when it has no parts (for example "/"), or "" for no path.
 */
export function folderName(path) {
  const text = String(path ?? "");
  const parts = text.split(/[\\/]+/).filter((part) => part !== "");
  return parts.length > 0 ? parts[parts.length - 1] : text;
}

/**
 * Give the name of the format of an import, as the person knows it ("COCO", "Pascal VOC", "LabelMe").
 * @param {string|null|undefined} format - the format the API uses (`coco`, `yolo`, `cvat`, `voc`, `labelme` or `masks`).
 * @returns {string} the name for a line of a report.
 */
export function sourceFormatName(format) {
  const names = { voc: "Pascal VOC", labelme: "LabelMe", masks: "PNG" };
  return names[format] ?? String(format ?? "").toUpperCase();
}
