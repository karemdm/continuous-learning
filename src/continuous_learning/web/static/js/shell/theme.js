/**
 * Light, dark or follow-the-system theme.
 *
 * "system" leaves `<html data-theme>` unset, so `color-scheme: light dark` in tokens.css follows the
 * operating system; "light" and "dark" set the attribute. The choice is saved in the browser.
 * theme-init.js applies the saved choice before the first paint.
 * @module shell/theme
 */

import { readSetting, writeSetting } from "./store.js";

/** The choices, in the order the toggle button cycles through them. */
export const THEMES = ["system", "light", "dark"];
const STORAGE_KEY = "theme";

/**
 * Give the theme choice now in use.
 * @returns {string} "system", "light" or "dark".
 */
export function currentTheme() {
  const saved = document.documentElement.dataset.theme;
  return THEMES.includes(saved) ? saved : "system";
}

/**
 * Apply and save a theme choice. Sends the event `cl:theme` on `document`.
 * @param {string} choice - "system", "light" or "dark" (anything else counts as "system").
 */
export function applyTheme(choice) {
  const root = document.documentElement;
  if (choice === "light" || choice === "dark") {
    root.dataset.theme = choice;
  } else {
    delete root.dataset.theme;
    choice = "system";
  }
  writeSetting(STORAGE_KEY, choice);
  document.dispatchEvent(new CustomEvent("cl:theme", { detail: { theme: choice } }));
}

/**
 * Switch between light and dark, using the theme in effect now (a "system" choice counts as the
 * operating system's setting). Dark becomes light; anything else becomes dark.
 */
export function toggleTheme() {
  const current = currentTheme();
  const dark = current === "dark" || (current === "system" && window.matchMedia("(prefers-color-scheme: dark)").matches);
  applyTheme(dark ? "light" : "dark");
}

/**
 * Apply the saved choice (theme-init.js already did it before the first paint; this also covers a
 * page where that script was blocked).
 */
export function initTheme() {
  const saved = readSetting(STORAGE_KEY, "system");
  const root = document.documentElement;
  if (saved === "light" || saved === "dark") {
    root.dataset.theme = saved;
  } else {
    delete root.dataset.theme;
  }
}
