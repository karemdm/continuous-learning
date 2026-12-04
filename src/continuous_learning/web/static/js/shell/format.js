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
 * Format a number with a fixed count of decimals (a measure such as 0.93).
 * @param {number} value - the number.
 * @param {number} [digits=2] - the decimals.
 * @returns {string} for example "0.93" in en and "0,93" in pt.
 */
export function formatDecimal(value, digits = 2) {
  return new Intl.NumberFormat(currentLocale(), { minimumFractionDigits: digits, maximumFractionDigits: digits }).format(value);
}

/**
 * Format a share as a whole percentage.
 * @param {number} fraction - a number from 0 to 1.
 * @returns {string} for example "30%" (the sign and spacing follow the language).
 */
export function formatPercent(fraction) {
  return new Intl.NumberFormat(currentLocale(), { style: "percent", maximumFractionDigits: 0 }).format(fraction);
}

const BYTE_UNITS = ["byte", "kilobyte", "megabyte", "gigabyte", "terabyte"];

/**
 * Format a size in bytes with the unit that fits (decimal units, as `Intl` knows them).
 * @param {number} bytes - the size.
 * @returns {string} for example "1.5 MB", "820 kB" or "12 byte" (the number and the unit follow the language).
 */
export function formatBytes(bytes) {
  let value = Math.max(0, bytes);
  let index = 0;
  while (value >= 1000 && index < BYTE_UNITS.length - 1) {
    value /= 1000;
    index += 1;
  }
  return new Intl.NumberFormat(currentLocale(), {
    style: "unit",
    unit: BYTE_UNITS[index],
    unitDisplay: "short",
    maximumFractionDigits: index === 0 || value >= 100 ? 0 : 1,
  }).format(value);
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
