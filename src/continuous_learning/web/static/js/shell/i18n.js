/**
 * Texts of the interface in pt and en: loading, `t(key, params)` with plurals, and language switching.
 *
 * The texts come from `GET /api/i18n/{lang}` (the same files as the server errors). A key with plural forms
 * is stored as `key.zero` (optional), `key.one` and `key.other`; `t("key", {count: 3})` picks the form with
 * `Intl.PluralRules`. A text with more than one count writes the words of each one inline as
 * `{name:one form|other form}`, for example `{done} of {total} {total:image|images}`, chosen by the value of `name`;
 * a form may hold placeholders (`{total:The only image|All {total} images}`).
 * Numbers passed as params are formatted by the language (`0,78` in pt, `0.78` in en).
 * @module shell/i18n
 */

import { readSetting, writeSetting } from "./store.js";

/** Languages of the interface, and the locale each one uses for `Intl` and `<html lang>`. */
export const LANGUAGES = ["pt", "en"];
const LOCALES = { pt: "pt-BR", en: "en" };
const STORAGE_KEY = "lang";
const COOKIE = "cl_lang";  // read by the server page, so the first paint is in the chosen language
const COOKIE_DAYS = 365;

let language = "en";
let texts = {};
let plurals = new Intl.PluralRules("en");
let numbers = new Intl.NumberFormat("en");

/** An inline choice of words by a count: `{name:one form|other form}`; a form may hold `{placeholders}`. */
const PLURAL_CHOICE = /\{(\w+):((?:[^{}|]|\{\w+\})*)\|((?:[^{}|]|\{\w+\})*)\}/g;

/**
 * Give the language now in use.
 * @returns {string} "pt" or "en".
 */
export function currentLanguage() {
  return language;
}

/**
 * Give the locale of the language now in use, for `Intl` (dates, numbers).
 * @returns {string} "pt-BR" or "en".
 */
export function currentLocale() {
  return LOCALES[language];
}

/**
 * Write a number with the separators of the language now in use (the formatter is made once per language, as a
 * screen of hundreds of boxes writes thousands of numbers).
 * @param {number} value - the number.
 * @returns {string} for example "5,000" in en and "5.000" in pt.
 */
export function formatCount(value) {
  return numbers.format(value);
}

/**
 * Tell whether a text key exists in the loaded language.
 * @param {string} key - the text key.
 * @returns {boolean} true if there is a text for it.
 */
export function hasText(key) {
  return Object.prototype.hasOwnProperty.call(texts, key);
}

/**
 * Pick the key to read for a count: `.zero`, then the CLDR form (`.one`, `.other`...), then `.other`.
 * @param {string} key - the base key of the plural text.
 * @param {number} count - the number the text is about.
 * @returns {string} the key to read.
 */
function pluralKey(key, count) {
  // zero takes the plural in both languages ("0 imagens"), although the rules of pt-BR put 0 with one
  const candidates = [`${key}.${count === 0 ? "other" : plurals.select(count)}`, `${key}.other`];
  if (count === 0) {
    candidates.unshift(`${key}.zero`);
  }
  return candidates.find(hasText) ?? key;
}

/**
 * Read a value of the params as a count: a number, or a whole number already written with separators.
 * @param {string|number} value - the value of a placeholder.
 * @returns {number} the count; NaN when the value is not a count.
 */
function countOf(value) {
  if (typeof value === "number") {
    return value;
  }
  const digits = String(value).replace(/[\s.,\u00a0]/g, "");
  return /^\d+$/.test(digits) ? Number(digits) : Number.NaN;
}

/**
 * Write the inline choices of a text: the one form for a count the language puts with one, else the other form.
 * @param {string} template - the text with `{name:one|other}` choices.
 * @param {Object<string, string|number>} params - the values of the placeholders.
 * @returns {string} the text with each choice replaced by its form (the other form when its value is not given).
 */
function choosePlurals(template, params) {
  return template.replace(PLURAL_CHOICE, (choice, name, one, other) => {
    if (!(name in params)) {
      return other;
    }
    const count = countOf(params[name]);
    // zero takes the plural in both languages, as in `pluralKey`
    return count !== 0 && plurals.select(count) === "one" ? one : other;
  });
}

/**
 * Translate a key.
 * @param {string} key - the text key, for example "ui.close".
 * @param {Object<string, string|number>} [params] - values for the `{name}` placeholders; a `count` (a number,
 *   or a whole number already written with separators) also selects the plural form.
 * @returns {string} the text; the key itself when the text is missing (so a gap is visible, never blank).
 */
export function t(key, params = {}) {
  const count = "count" in params ? countOf(params.count) : Number.NaN;
  const textKey = Number.isNaN(count) ? key : pluralKey(key, count);
  const template = choosePlurals(texts[textKey] ?? key, params);
  return template.replace(/\{(\w+)\}/g, (placeholder, name) => {
    if (!(name in params)) {
      return placeholder;
    }
    const value = params[name];
    return typeof value === "number" ? numbers.format(value) : String(value);
  });
}

/**
 * Write the texts into the page: `data-i18n` sets the text, `data-i18n-aria-label`, `data-i18n-title` and
 * `data-i18n-placeholder` set those attributes.
 * @param {ParentNode} [root=document] - the part of the page to translate.
 */
export function translateDom(root = document) {
  for (const element of root.querySelectorAll("[data-i18n]")) {
    element.textContent = t(element.dataset.i18n);
  }
  for (const element of root.querySelectorAll("[data-i18n-aria-label]")) {
    element.setAttribute("aria-label", t(element.dataset.i18nAriaLabel));
  }
  for (const element of root.querySelectorAll("[data-i18n-title]")) {
    element.setAttribute("title", t(element.dataset.i18nTitle));
  }
  for (const element of root.querySelectorAll("[data-i18n-placeholder]")) {
    element.setAttribute("placeholder", t(element.dataset.i18nPlaceholder));
  }
}

/**
 * Choose the first language: the saved one, else the browser language, else the language of the server page.
 * @returns {string} "pt" or "en".
 */
function pickInitialLanguage() {
  const saved = readSetting(STORAGE_KEY);
  if (LANGUAGES.includes(saved)) {
    return saved;
  }
  for (const tag of navigator.languages ?? [navigator.language]) {
    const primary = String(tag).toLowerCase().split("-")[0];
    if (LANGUAGES.includes(primary)) {
      return primary;
    }
  }
  const served = document.documentElement.dataset.defaultLang;
  return LANGUAGES.includes(served) ? served : "en";
}

/**
 * Keep the language in a cookie, so the server page is drawn in it from the first paint.
 * @param {string} code - "pt" or "en".
 */
function rememberForServer(code) {
  document.cookie = `${COOKIE}=${code}; path=/; max-age=${COOKIE_DAYS * 86400}; SameSite=Lax`;
}

/**
 * Load a language, apply it to the page and (when asked) remember it.
 * Sends the event `cl:language` on `document` when done.
 * @param {string} code - "pt" or "en".
 * @param {boolean} [remember=true] - save the choice in the browser.
 * @returns {Promise<void>} resolves when the page shows the new language.
 * @throws {Error} if the texts cannot be loaded (the page keeps the previous language).
 */
export async function setLanguage(code, remember = true) {
  if (!LANGUAGES.includes(code)) {
    throw new Error(`unsupported language: ${code}`);
  }
  const response = await fetch(`/api/i18n/${code}`, { headers: { Accept: "application/json" } });
  if (!response.ok) {
    throw new Error(`texts of "${code}" not available (${response.status})`);
  }
  texts = await response.json();
  language = code;
  plurals = new Intl.PluralRules(LOCALES[code]);
  numbers = new Intl.NumberFormat(LOCALES[code]);
  document.documentElement.lang = LOCALES[code];
  if (remember) {
    writeSetting(STORAGE_KEY, code);
    rememberForServer(code);
  }
  translateDom();
  document.dispatchEvent(new CustomEvent("cl:language", { detail: { language: code } }));
}

/**
 * Start the texts: load the first language without saving it (only an explicit choice is saved), then show the page
 * first-paint.js hid while it waited for another language than the server wrote (also when the texts fail).
 * @returns {Promise<void>} resolves when the page is translated.
 */
export async function initI18n() {
  const saved = readSetting(STORAGE_KEY);
  if (LANGUAGES.includes(saved)) {
    rememberForServer(saved);  // a choice made before the cookie existed
  }
  try {
    await setLanguage(pickInitialLanguage(), false);
  } finally {
    delete document.documentElement.dataset.langPending;
  }
}
