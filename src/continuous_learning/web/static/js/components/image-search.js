/**
 * The file name search of the Data grid: one search box next to the task and job selects. The grid shows the
 * images whose file name contains the text (any case), a short moment after the person stops typing; Esc
 * clears it. It composes with every other filter of the page.
 * @module components/image-search
 */

import { el } from "../shell/dom.js";
import { t } from "../shell/i18n.js";

/** How long (ms) after the last key the grid is asked again. */
export const SEARCH_DELAY_MS = 300;

/** The longest text of the search (the server refuses more with 422). */
export const SEARCH_MAX = 200;

/**
 * Turn the text of the search into the query parameter of the images list.
 * @param {string} text - what the person typed.
 * @returns {Object<string, string>} `{q: text}` without surrounding spaces, or nothing when it is blank.
 */
export function searchQuery(text) {
  const clean = text.trim();
  return clean === "" ? {} : { q: clean };
}

/**
 * Create the search box.
 * @param {Object} options - how it works.
 * @param {Function} options.onChange - called with the trimmed text when it changed and the person paused typing
 *   (at once on Esc or `clear`).
 * @returns {Object} the box: `element`, `text()` (the text now applied), `clear()` (empty it and apply at once),
 *   `set(text)` (show a text as applied without calling `onChange`: a view put it there) and `refresh()` (write its
 *   texts again after a language change).
 */
export function createImageSearch({ onChange }) {
  let applied = "";
  let timer = 0;
  const input = el("input", {
    type: "search",
    class: "input image-search-input",
    id: "data-search-input",
    autocomplete: "off",
    autocapitalize: "off",
    spellcheck: "false",
    maxlength: String(SEARCH_MAX),
    enterkeyhint: "search",
  });
  const element = el("div", { class: "field image-search" }, input);

  /**
   * Apply the text now, when it differs from the one the grid shows.
   */
  function apply() {
    window.clearTimeout(timer);
    const next = input.value.trim();
    if (next !== applied) {
      applied = next;
      onChange(next);
    }
  }

  input.addEventListener("input", () => {
    window.clearTimeout(timer);
    timer = window.setTimeout(apply, SEARCH_DELAY_MS);
  });
  input.addEventListener("keydown", (event) => {
    if (event.key === "Enter") {
      event.preventDefault();
      apply();
    } else if (event.key === "Escape" && input.value !== "") {
      event.preventDefault();
      event.stopPropagation();
      input.value = "";
      apply();
    }
  });
  input.addEventListener("search", apply);  // the clear button of the browser

  /**
   * Write the texts in the current language.
   */
  function refresh() {
    input.setAttribute("aria-label", t("ui.data.search"));
    input.setAttribute("placeholder", t("ui.data.search_placeholder"));
  }

  refresh();
  return {
    element,
    text: () => applied,
    clear() {
      input.value = "";
      apply();
    },
    set(text) {
      window.clearTimeout(timer);
      input.value = text;
      applied = text.trim();
    },
    refresh,
  };
}