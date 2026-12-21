/**
 * Per-browser preferences (language, theme, shortcuts) in localStorage, and values kept for one tab (the search of
 * the projects list) in sessionStorage.
 *
 * Storage can be missing or throw (private window, blocked site data), so every access is wrapped and the
 * app works without it: a failed read gives the fallback and a failed write is ignored.
 * @module shell/store
 */

const PREFIX = "cl.";

/**
 * Read a saved preference.
 * @param {string} key - name of the preference, without the prefix.
 * @param {string|null} [fallback=null] - value when nothing is saved or storage is unavailable.
 * @returns {string|null} the saved text, or the fallback.
 */
export function readSetting(key, fallback = null) {
  try {
    const value = window.localStorage.getItem(PREFIX + key);
    return value === null ? fallback : value;
  } catch (error) {
    return fallback;
  }
}

/**
 * Save a preference.
 * @param {string} key - name of the preference, without the prefix.
 * @param {string} value - text to keep.
 * @returns {boolean} true if it was saved; false if storage is unavailable.
 */
export function writeSetting(key, value) {
  try {
    window.localStorage.setItem(PREFIX + key, value);
    return true;
  } catch (error) {
    return false;
  }
}

/**
 * Read a value kept for this tab only (sessionStorage): it lasts until the tab is closed.
 * @param {string} key - name of the value, without the prefix.
 * @param {string} [fallback=""] - value when nothing is kept or storage is unavailable.
 * @returns {string} the kept text, or the fallback.
 */
export function readSessionValue(key, fallback = "") {
  try {
    const value = window.sessionStorage.getItem(PREFIX + key);
    return value === null ? fallback : value;
  } catch (error) {
    return fallback;
  }
}

/**
 * Keep a value for this tab only; an empty text forgets it.
 * @param {string} key - name of the value, without the prefix.
 * @param {string} value - text to keep.
 */
export function writeSessionValue(key, value) {
  try {
    if (value) {
      window.sessionStorage.setItem(PREFIX + key, value);
    } else {
      window.sessionStorage.removeItem(PREFIX + key);
    }
  } catch (error) {
    // storage blocked: the value lasts as long as the page
  }
}
