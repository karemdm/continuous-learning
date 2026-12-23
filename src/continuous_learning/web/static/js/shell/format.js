/**
 * Dates, times and numbers in the language of the interface.
 * @module shell/format
 */

import { currentLocale, t } from "./i18n.js";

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
  return new Intl.DateTimeFormat(currentLocale(), { dateStyle: "medium", timeStyle: "short" }).format(date);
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
  return new Intl.DateTimeFormat(currentLocale(), { dateStyle: "medium" }).format(date);
}

/**
 * Format a whole number for the person reading it (thousands separator of the language).
 * @param {number} value - the number.
 * @returns {string} for example "5,000" in en and "5.000" in pt.
 */
export function formatNumber(value) {
  return new Intl.NumberFormat(currentLocale()).format(value);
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
  return new Intl.ListFormat(currentLocale(), { type }).format(items);
}

/**
 * Format a number with a fixed count of decimals (a measure such as 0.93).
 * @param {number} value - the number.
 * @param {number} [digits=2] - the decimals.
 * @returns {string} for example "0.93" in en and "0,93" in pt.
 */
export function formatDecimal(value, digits = 2) {
  return new Intl.NumberFormat(currentLocale(), { minimumFractionDigits: digits, maximumFractionDigits: digits }).format(value);
}

/**
 * Format a share as a percentage, whole by default.
 * @param {number} fraction - a number from 0 to 1.
 * @param {number} [digits=0] - the most decimals to keep (a tenth: 1).
 * @returns {string} for example "30%" or, with one digit, "99.5%" (the sign and spacing follow the language).
 */
export function formatPercent(fraction, digits = 0) {
  return new Intl.NumberFormat(currentLocale(), { style: "percent", maximumFractionDigits: digits }).format(fraction);
}

/**
 * Format the time of day of a moment in the language of the interface.
 * @param {Date} [moment] - the moment (now by default).
 * @returns {string} for example "11:03 AM" in en and "11:03" in pt.
 */
export function formatTime(moment = new Date()) {
  return new Intl.DateTimeFormat(currentLocale(), { timeStyle: "medium" }).format(moment);
}

/**
 * Format the zoom of an image in the language of the interface.
 * @param {number} zoom - 1 is "fit".
 * @returns {string} for example "2.5×" in English, "2,5×" in Portuguese.
 */
export function formatZoom(zoom) {
  return `${new Intl.NumberFormat(currentLocale(), { maximumFractionDigits: 1 }).format(zoom)}×`;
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
  return new Intl.NumberFormat(currentLocale(), { style: "unit", unit, unitDisplay: "short" }).format(value);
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
