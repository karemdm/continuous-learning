/**
 * Dates in the language of the interface.
 * @module shell/format
 */

import { currentLocale } from "./i18n.js";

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
 * Format the size of a download for the person deciding whether to agree to it.
 * @param {number} bytes - the size in bytes.
 * @returns {string} a rounded size in MB, or in GB from 1,000 MB (for example "85 MB", "1.2 GB" or "1,2 GB").
 */
export function formatSize(bytes) {
  const mb = bytes / 1_000_000;
  if (mb >= 1000) {
    return `${new Intl.NumberFormat(currentLocale(), { maximumFractionDigits: 1 }).format(mb / 1000)} GB`;
  }
  return `${formatNumber(Math.max(1, Math.round(mb)))} MB`;
}

/**
 * Format a share as a whole percentage.
 * @param {number} fraction - a number from 0 to 1.
 * @returns {string} for example "30%" (the sign and spacing follow the language).
 */
export function formatPercent(fraction) {
  return new Intl.NumberFormat(currentLocale(), { style: "percent", maximumFractionDigits: 0 }).format(fraction);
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
