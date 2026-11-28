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
